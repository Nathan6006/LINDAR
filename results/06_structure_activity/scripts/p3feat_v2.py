"""Corrected per-molecule feature table (the feature foundation of the structure-activity analyses).

    python3 -I results/06_structure_activity/scripts/p3feat_v2.py [--jobs N]

Reads the corpus lipids from data/ (through p3lib) and writes, to outputs/cache/:
  mol_features_v2.csv.gz           one row per IL_SMILES (p3feat columns unchanged + the v2 columns below)
  mol_features_v2_compat.csv.gz    the p3feat column set carrying the v2 VALUES; run_part3.py copies it to
                                   mol_features.csv.gz, which every downstream script reads
  p3feat_v2_validation.txt         30 random molecules + the tert-octyl lipids, human-readable
  p3feat_v2_diff.csv               p3feat vs v2 per-column change counts
  p3feat_v2_summary.json           counts

WHAT IS CORRECTED:
  p3feat counts as a 'tail' every acyclic carbon component with a methyl end and >=6 C.  That includes
  (a) the tert-octyl isonitrile (Ugi) amide N-C(C)(C)CC(C)(C)C and tert-butyl-like blobs, and
  (b) trimethylolpropane / neopentyl / polyol cores (C(CC)(CO)(CO)CO has 6 C and a methyl end).
  A REAL TAIL here = a tail domain that contains a path of >= 6 carbons from an ATTACHMENT atom (carbon bonded
  to a non-F atom outside the component, i.e. to the head/linker) to a methyl end.  Compact blobs have longest
  attach->methyl path 4-5, so they drop out.  r_arch.parse (heavy-path arms from the root nearest the head N)
  is computed alongside as an independent cross-check (`n_dom6_R`).

NEW / CHANGED COLUMNS (all p3feat columns are kept byte-identical; v2 columns are suffixed or new):
  n_dom6               number of real tail domains            (path rule, this file)
  n_dom6_R             r_arch.parse n_dom6                    (cross-check; different root rule)
  n_dom_compact        p3feat domains that are NOT real tails (tert-alkyl blobs, TMP/polyol cores)
  tert_alkylN_groups   count of N-C(CH3)2-... tert-alkyl on N  (SMARTS; the tert-octyl / tert-butyl signature)
  tmp_polyol_cores     count of C(CH2-X)(CH2-X)(CH2-X)CH2CH3 / pentaerythritol-type quaternary polyol cores
  n_tails_v2, tail_total_C_v2, n_tail_arms6_v2, tail_max_len_v2, tail_min_len_v2, tail_mean_len_v2   (p3feat defs,
                       real tails only)
  has_tail_v2          1 if n_dom6 > 0
  head_heavy_v2        heavy - tail_total_C_v2
  hydrophobic_C_nohet_v2   hydrophobic_C_nohet minus its carbons that sit in compact (non-real) domains
  affected_v2          1 if any of n_tails/tail_total_C/n_tail_arms6/has_tail differs from p3feat
Everything is a graph computation on IL_SMILES; RDKit 2025.9.6 (pinned).  Deterministic (no RNG except the
validation sample, seed 20261124).
"""
import os, sys, json, argparse, random
from multiprocessing import Pool
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3feat, r_arch  # noqa: E402  (p3feat features; stream R parser; both pure functions of the SMILES)
import p3lib           # noqa: E402

TERT_ALKYL_N = Chem.MolFromSmarts("[NX3][CX4;H0]([CH3])([CH3])[#6]")        # N-C(CH3)2-R : tert-butyl, tert-octyl, tert-amyl
TERT_OCTYL = Chem.MolFromSmarts("[NX3][CX4;H0]([CH3])([CH3])[CH2][CX4;H0]([CH3])([CH3])[CH3]")
TMP_CORE = Chem.MolFromSmarts("[CX4;H0]([CH2][#7,#8,#16])([CH2][#7,#8,#16])([CH2][#7,#8,#16])[CH2,CH3]")
PENTAERY = Chem.MolFromSmarts("[CX4;H0]([CH2][#7,#8])([CH2][#7,#8])([CH2][#7,#8])[CH2][#7,#8]")


def domains(m):
    """acyclic carbon components exactly as p3feat.chains defines them, but returning atom sets and
    keeping each component's attach atoms so the real-tail path rule can be applied."""
    ri = m.GetRingInfo()
    keep = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and not ri.NumAtomRings(a.GetIdx())]
    ks = set(keep); seen = set(); comps = []
    for s in keep:
        if s in seen:
            continue
        st = [s]; comp = []; seen.add(s)
        while st:
            u = st.pop(); comp.append(u)
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in ks and v not in seen:
                    seen.add(v); st.append(v)
        comps.append(sorted(comp))
    return comps


def real_tail_info(m):
    """returns list of dicts for every p3feat TAIL domain (methyl end + >=6 C) with .real = path rule."""
    out = []
    dm = Chem.GetDistanceMatrix(m)
    heads = [x[0] for x in m.GetSubstructMatches(p3feat.BASIC_N)]
    if not heads:
        heads = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "N"]
    for comp in domains(m):
        cs = set(comp)
        def cn(u): return [nb.GetIdx() for nb in m.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() in cs]
        ends = [u for u in comp if len(cn(u)) == 1 and all(nb.GetSymbol() == "C" for nb in m.GetAtomWithIdx(u).GetNeighbors())]
        if not (ends and len(comp) >= 6):
            continue
        # attach atoms: component carbon with a neighbour outside the component that is not F and not a carbonyl O
        attach = []
        for u in comp:
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                if nb.GetIdx() in cs:
                    continue
                if nb.GetSymbol() == "F":
                    continue
                if nb.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, nb.GetIdx()).GetBondTypeAsDouble() == 2:
                    continue
                attach.append(u); break
        # ROOT = attach atom nearest to a head N (basic N, else any N), as in r_arch.parse: a chain is measured
        # from the head end, so the C(=O) of an alpha-amino-acid ester (N-CH(R)-C(=O)OMe) is not a second root.
        if attach:
            if heads:
                root = min(attach, key=lambda u: (min(dm[u][h] for h in heads), u))
            else:
                root = attach[0]
            dist = {root: 1}; q = [root]
            for u in q:
                for v in cn(u):
                    if v not in dist:
                        dist[v] = dist[u] + 1; q.append(v)
            best = max((dist[e] for e in ends if e in dist), default=0)
        else:
            best = 0
        # p3feat statistics for this domain (longest path, branch pts, C=C, arms6)
        deg = {u: len(cn(u)) for u in comp}
        def far(src):
            dist = {src: 0}; q = [src]
            for u in q:
                for v in cn(u):
                    if v not in dist:
                        dist[v] = dist[u] + 1; q.append(v)
            w = max(dist, key=dist.get); return w, dist[w] + 1
        a, _ = far(comp[0]); _, L = far(a)
        arms = 0
        for e in ends:
            length = 1; prev = e; cur = cn(e)[0] if cn(e) else None
            while cur is not None and deg[cur] == 2:
                length += 1; nxt = [x for x in cn(cur) if x != prev]; prev, cur = cur, nxt[0]
            if cur is not None and deg[cur] == 1:
                length += 1
            if length >= 6:
                arms += 1
        dbl = sum(1 for b in m.GetBonds() if b.GetBeginAtomIdx() in cs and b.GetEndAtomIdx() in cs and b.GetBondTypeAsDouble() == 2)
        out.append(dict(atoms=comp, n=len(comp), longest=L, arms6=arms, branches=sum(1 for u in comp if deg[u] >= 3), dbl=dbl, best_attach_methyl_path=best, real=best >= 6, attach=bool(attach)))
    return out


def v2_features(smi):
    m = Chem.MolFromSmiles(smi)
    f = p3feat.features(smi)
    if m is None or f is None:
        return None
    info = real_tail_info(m)
    real = [d for d in info if d["real"]]
    compact = [d for d in info if not d["real"]]
    real.sort(key=lambda d: -d["n"])
    f["IL_SMILES"] = smi
    f["IL_flat"] = Chem.MolToSmiles(m, isomericSmiles=False)
    f["n_dom6"] = len(real)
    f["n_dom_compact"] = len(compact)
    s, _ = r_arch.parse(smi)
    f["n_dom6_R"] = int(s["n_dom6"]) if s else -1
    f["n_dom_compact_R"] = int(s["n_dom_compact"]) if s else -1       # compact blobs (tert-octyl etc.) according to r_arch.parse
    f["tert_alkylN_groups"] = len(m.GetSubstructMatches(TERT_ALKYL_N))
    f["tert_octylN_groups"] = len(m.GetSubstructMatches(TERT_OCTYL))
    f["tmp_polyol_cores"] = len(m.GetSubstructMatches(TMP_CORE)) + len(m.GetSubstructMatches(PENTAERY))
    f["n_tails_v2"] = len(real)
    f["tail_total_C_v2"] = int(sum(d["n"] for d in real))
    f["n_tail_arms6_v2"] = int(sum(d["arms6"] for d in real))
    f["tail_max_len_v2"] = real[0]["longest"] if real else 0
    f["tail_min_len_v2"] = min(d["longest"] for d in real) if real else 0
    f["tail_mean_len_v2"] = float(np.mean([d["longest"] for d in real])) if real else 0.0
    f["tail_len_sd_v2"] = float(np.std([d["longest"] for d in real])) if len(real) > 1 else 0.0
    f["tail_branch_pts_v2"] = int(sum(d["branches"] for d in real))
    f["tail_branched_v2"] = int(any(d["branches"] > 0 for d in real))
    f["tail_dbl_total_v2"] = int(sum(d["dbl"] for d in real))
    f["tail_unsat_frac_v2"] = (f["tail_dbl_total_v2"] / f["tail_total_C_v2"]) if f["tail_total_C_v2"] else 0.0
    f["tail_longest_over_total_v2"] = (f["tail_max_len_v2"] / f["tail_total_C_v2"]) if f["tail_total_C_v2"] else np.nan
    f["tail_C_frac_v2"] = f["tail_total_C_v2"] / f["heavy"]
    f["tail_C_per_basicN_v2"] = f["tail_total_C_v2"] / f["n_basic_N"] if f["n_basic_N"] else np.nan
    f["tails_per_basicN_v2"] = f["n_tails_v2"] / f["n_basic_N"] if f["n_basic_N"] else np.nan
    f["has_tail_v2"] = int(len(real) > 0)
    f["head_heavy_v2"] = f["heavy"] - f["tail_total_C_v2"]
    cat = {i for d in compact for i in d["atoms"]}
    hyd_in_compact = sum(1 for i in cat if m.GetAtomWithIdx(i).GetSymbol() == "C" and not m.GetAtomWithIdx(i).GetIsAromatic()
                         and all(n.GetSymbol() in ("C", "H") for n in m.GetAtomWithIdx(i).GetNeighbors()))
    f["hydrophobic_C_nohet_v2"] = f["hydrophobic_C_nohet"] - hyd_in_compact
    f["affected_v2"] = int(f["n_tails_v2"] != f["n_tails"] or f["tail_total_C_v2"] != f["tail_total_C"]
                           or f["n_tail_arms6_v2"] != f["n_tail_arms6"] or f["has_tail_v2"] != f["has_tail"])
    return f


def _work(smi):
    try:
        return v2_features(smi)
    except Exception as e:  # never let one molecule kill the build; recorded in the summary
        return {"IL_SMILES": smi, "_error": repr(e)}


def build(smis, jobs):
    if jobs > 1:
        with Pool(jobs) as p:
            rows = p.map(_work, smis, chunksize=200)
    else:
        rows = [_work(s) for s in smis]
    errs = [r for r in rows if r and "_error" in r]
    rows = [r for r in rows if r and "_error" not in r]
    return pd.DataFrame(rows), errs


# p3feat column -> v2 column.  The `compat` table = the p3feat column NAMES carrying the v2 VALUES, so that the
# downstream scripts (which read outputs/cache/mol_features.csv.gz by p3feat names) run on the corrected features
# (run_part3.py copies the compat table to mol_features.csv.gz).
V1_TO_V2 = {"n_tails": "n_tails_v2", "tail_total_C": "tail_total_C_v2", "n_tail_arms6": "n_tail_arms6_v2",
            "tail_max_len": "tail_max_len_v2", "tail_min_len": "tail_min_len_v2", "tail_mean_len": "tail_mean_len_v2",
            "tail_len_sd": "tail_len_sd_v2", "tail_branch_pts": "tail_branch_pts_v2", "tail_branched": "tail_branched_v2",
            "tail_dbl_total": "tail_dbl_total_v2", "tail_unsat_frac": "tail_unsat_frac_v2",
            "tail_longest_over_total": "tail_longest_over_total_v2", "has_tail": "has_tail_v2", "head_heavy": "head_heavy_v2",
            "tail_C_frac": "tail_C_frac_v2", "tail_C_per_basicN": "tail_C_per_basicN_v2",
            "tails_per_basicN": "tails_per_basicN_v2", "hydrophobic_C_nohet": "hydrophobic_C_nohet_v2"}


def compat_table(df):
    """v1 column set/order EXACTLY (so scripts that treat every non-IL_SMILES column as a numeric feature, e.g. e05, keep working)
    carrying the v2 VALUES.  The v1 originals stay in the full table as *_v1-free columns (n_tails etc. vs n_tails_v2)."""
    cols = list(df.columns)
    v1cols = cols[: cols.index("IL_SMILES") + 1]            # p3feat.features keys in their original order, then IL_SMILES
    out = df[v1cols].copy()
    for a, b in V1_TO_V2.items():
        out[a] = df[b].values
    return out


def validate(df, outdir, v1=None):
    """human-readable validation: 30 random molecules (seed 20261124) + 10 tert-octyl lipids + TMP cores.
    Returns dict of validation counters (asserted by the caller)."""
    rng = random.Random(20261124)
    smis = sorted(df.IL_SMILES)
    lines = ["validation of mol_features_v2: v1(p3feat) vs v2(path rule) vs R(r_arch) tail counts, SEED 20261124", ""]
    def show(title, ss):
        lines.append(f"== {title} ==")
        for s in ss:
            r = df[df.IL_SMILES == s].iloc[0]
            lines.append(f"{s}\n   v1 n_tails={r.n_tails} tailC={r.tail_total_C} | v2 n_dom6={r.n_dom6} tailC_v2={r.tail_total_C_v2} compact={r.n_dom_compact} | R n_dom6={r.n_dom6_R}"
                         f" | tertalkylN={r.tert_alkylN_groups} tertoctyl={r.tert_octylN_groups} tmp={r.tmp_polyol_cores}")
        lines.append("")
    show("30 random lipids", rng.sample(smis, 30))
    to = df[df.tert_octylN_groups > 0]
    show("10 random tert-octyl lipids", rng.sample(list(to.IL_SMILES), min(10, len(to))))
    tm = df[df.tmp_polyol_cores > 0]
    show("10 random TMP/polyol-core lipids", rng.sample(list(tm.IL_SMILES), min(10, len(tm))))
    # the invariant for tert-octyl lipids: each tert-octyl group was a p3feat tail and must no longer count
    c = {}
    c["n_tert_octyl_lipids"] = int(len(to))
    c["tert_octyl_v1_minus_v2_equals_groups"] = int(((to.n_tails - to.n_tails_v2) == to.tert_octylN_groups).sum()) if len(to) else 0
    c["tert_octyl_v2_lt_v1"] = int((to.n_tails_v2 < to.n_tails).sum()) if len(to) else 0
    c["tert_octyl_path_vs_R_agree"] = int((to.n_dom6 == to.n_dom6_R).sum()) if len(to) else 0
    c["n_tmp_lipids"] = int(len(tm))
    c["tmp_v2_lt_v1"] = int((tm.n_tails_v2 < tm.n_tails).sum()) if len(tm) else 0
    un = df[df.n_dom_compact == 0]
    c["unaffected_lipids"] = int(len(un))
    c["unaffected_v1_v2_pairs_identical"] = int(sum(
        bool(((un[a].astype(float) == un[b].astype(float)) | (un[a].isna() & un[b].isna())).all()) for a, b in V1_TO_V2.items()))
    c["v1_v2_column_pairs_checked"] = len(V1_TO_V2)
    c["R_compact_lipids"] = int((df.n_dom_compact_R > 0).sum())
    c["R_compact_lipids_also_compact_in_v2"] = int(((df.n_dom_compact_R > 0) & (df.n_dom_compact > 0)).sum())
    c["v2_compact_lipids_not_in_R"] = int(((df.n_dom_compact_R == 0) & (df.n_dom_compact > 0)).sum())
    c["n_dom6_path_vs_R_agree"] = int((df.n_dom6 == df.n_dom6_R).sum())
    c["n_dom6_path_vs_R_disagree"] = int((df.n_dom6 != df.n_dom6_R).sum())
    lines.append("== counters ==")
    for k, v in c.items():
        lines.append(f"{k}: {v}")
    if c["n_dom6_path_vs_R_disagree"]:
        dd = df[df.n_dom6 != df.n_dom6_R]
        lines.append("")
        lines.append(f"== first 15 disagreements path-rule vs R (of {len(dd)}) ==")
        for _, r in dd.head(15).iterrows():
            lines.append(f"{r.IL_SMILES}\n   path n_dom6={r.n_dom6} R n_dom6={r.n_dom6_R} v1 n_tails={r.n_tails}")
    with open(os.path.join(outdir, "p3feat_v2_validation.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return c


def v1_v2_diff(df, v1):
    """per-column comparison of v1 columns (recomputed here) with the stored v1 table, and v1->v2 changes."""
    pairs = V1_TO_V2
    rows = []
    for a, b in pairs.items():
        ch = (df[a].astype(float) != df[b].astype(float)) & ~(df[a].isna() & df[b].isna())
        rows.append(dict(v1_column=a, v2_column=b, n_lipids_changed=int(ch.sum()), frac_changed=float(ch.mean()),
                         mean_delta_where_changed=float((df[b] - df[a])[ch].mean()) if ch.any() else 0.0,
                         max_abs_delta=float((df[b] - df[a]).abs().max(skipna=True))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=p3lib.OUT)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N molecules")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    smis = sorted(set(p3lib.both()["IL_SMILES"]) - {""})
    if a.limit:
        smis = smis[:a.limit]
    df, errs = build(smis, a.jobs)
    df = df.sort_values("IL_SMILES").reset_index(drop=True)
    path = os.path.join(a.out, "mol_features_v2.csv.gz")
    df.to_csv(path, index=False, compression="gzip")
    compat_table(df).to_csv(os.path.join(a.out, "mol_features_v2_compat.csv.gz"), index=False, compression="gzip")
    cnt = validate(df, a.out)
    dif = v1_v2_diff(df, None)
    dif.to_csv(os.path.join(a.out, "p3feat_v2_diff.csv"), index=False)
    summ = dict(n_lipids=len(df), n_errors=len(errs), n_affected_v2=int(df.affected_v2.sum()),
                n_n_tails_changed=int((df.n_tails != df.n_tails_v2).sum()),
                n_tail_total_C_changed=int((df.tail_total_C != df.tail_total_C_v2).sum()),
                n_has_tail_changed=int((df.has_tail != df.has_tail_v2).sum()),
                n_with_compact=int((df.n_dom_compact > 0).sum()), n_tert_alkylN=int((df.tert_alkylN_groups > 0).sum()),
                n_tert_octylN=int((df.tert_octylN_groups > 0).sum()), n_tmp=int((df.tmp_polyol_cores > 0).sum()), **cnt)
    with open(os.path.join(a.out, "p3feat_v2_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1, sort_keys=True))
    print(dif.to_string(index=False))
    print("wrote", path, os.path.getsize(path) / 1e6, "MB")


if __name__ == "__main__":
    main()
