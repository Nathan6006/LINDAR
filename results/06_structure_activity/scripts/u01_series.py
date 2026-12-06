"""U01: series labels per (block, lipid) under three definitions (five labels):
  (a) prefix  : stream-I library family (outputs/cache/i01_prefix_map.csv fam_a; token = IL_head_name or experiment-specific regex; merged across
                experiments only when canonical head SMILES identical -- irrelevant within a block). Tokens 'other'/'na' and reference lipids removed.
  (b) bu60/bu70 : rdkit.ML.Cluster.Butina.ClusterData on count ECFP4 (Morgan r=2, 2048, useCounts) Tanimoto distance cutoff 0.4/0.3, computed
                per block over that block's lipids (real rdkit routine, not the sparse re-implementation).
  (c) headcore: lipids in a block sharing the same Q head-slot core_key (amine head cut, dummy at attachment): HEADS vary, rest identical.
      A lipid with several slots takes the slot key shared by most lipids in the block (ties: lexicographic).
      tailcore: same skeleton after replacing every tail domain (stream-R definition: acyclic C domain, >=6 C, >=1 methyl-type leaf,
      with an attachment) by a dummy: TAILS vary, head+linker identical.
Output outputs/cache/u01_series_labels.csv.gz ; outputs/cache/u01_checks.txt (verification)."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.ML.Cluster import Butina
import u_common as U, r_arch
RDLogger.DisableLog("rdApp.*")
gen = G.GetMorganGenerator(radius=2, fpSize=2048)


def tail_core(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return ""
    inC, comps = r_arch._domains(m)
    acyl = r_arch._acyl_carbons(m)
    tail = set()
    for comp in comps:
        cs = set(comp); leaf = False; attach = False
        for u in comp:
            at = m.GetAtomWithIdx(u)
            dn = [n.GetIdx() for n in at.GetNeighbors() if n.GetIdx() in cs]
            non = [n for n in at.GetNeighbors() if n.GetIdx() not in cs]
            non_c = [n for n in non if not (n.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, n.GetIdx()).GetBondTypeAsDouble() == 2)]
            if len(dn) <= 1 and all(n.GetSymbol() == "F" for n in non_c) and u not in acyl: leaf = True
            if any(n.GetSymbol() != "F" for n in non_c): attach = True
        if leaf and len(comp) >= 6 and attach:
            tail |= cs
    if not tail: return "NOTAIL"
    # drop carbonyl O of acyl carbons in tail with the tail
    drop = set(tail)
    for u in list(tail):
        for n in m.GetAtomWithIdx(u).GetNeighbors():
            if n.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, n.GetIdx()).GetBondTypeAsDouble() == 2:
                drop.add(n.GetIdx())
    bonds = [b.GetIdx() for b in m.GetBonds() if (b.GetBeginAtomIdx() in drop) != (b.GetEndAtomIdx() in drop)]
    em = Chem.FragmentOnBonds(m, bonds, addDummies=True, dummyLabels=[(0, 0)] * len(bonds))
    frs = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
    keep = []
    for f in frs:
        if any(i < m.GetNumAtoms() and i in drop for i in f): continue
        keep.append(Chem.MolFragmentToSmiles(em, atomsToUse=list(f), canonical=True))
    return ".".join(sorted(keep))


def butina_block(args):
    bk, smis = args
    fps = [gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in smis]
    n = len(fps); dist = []
    for i in range(1, n):
        dist.extend((1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))).tolist())
    out = {}
    for nm, c in (("bu60", 0.4), ("bu70", 0.3)):
        cs = Butina.ClusterData(dist, n, c, isDistData=True); lab = np.empty(n, int)
        for ci, mem in enumerate(cs): lab[list(mem)] = ci
        out[nm] = lab
    return bk, out


if __name__ == "__main__":
    t0 = time.time()
    parts = []
    for arm in ("vitro", "vivo"):
        parts.append(U.lipid_block_table(arm, "all"))
    T = pd.concat(parts, ignore_index=True)[["arm", "block", "IL_SMILES", "IL_name", "lab", "exp"]]
    # (a) prefix
    pm = pd.read_csv(os.path.join(U.R, "i01_prefix_map.csv"), keep_default_na=False)
    pm = pm.drop_duplicates(["Experiment_ID", "IL_name", "IL_SMILES"])[["Experiment_ID", "IL_name", "IL_SMILES", "token", "rule", "fam_a"]]
    T = T.merge(pm, left_on=["exp", "IL_name", "IL_SMILES"], right_on=["Experiment_ID", "IL_name", "IL_SMILES"], how="left").drop(columns="Experiment_ID")
    bad = T.token.isin(["other", "na", "NA", ""]) | T.rule.isin(["reference"]) | T.token.isna()
    T["prefix"] = np.where(bad, None, T.fam_a)
    # (b) butina per block, parallel
    jobs = [(bk, g.IL_SMILES.tolist()) for bk, g in T.groupby("block", sort=False)]
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = dict(p.map(butina_block, jobs, chunksize=1))
    for nm in ("bu60", "bu70"):
        T[nm] = None
    for bk, g in T.groupby("block", sort=False):
        T.loc[g.index, "bu60"] = [f"{bk}#{c}" for c in res[bk]["bu60"]]
        T.loc[g.index, "bu70"] = [f"{bk}#{c}" for c in res[bk]["bu70"]]
    print("butina done", round(time.time() - t0), "s", flush=True)
    # (c) headcore
    q = pd.read_csv(os.path.join(U.R, "q02_slots.csv.gz"), usecols=["IL_SMILES", "slot", "kind", "core_key"]).dropna(subset=["core_key"])
    qk = q.groupby("IL_SMILES").core_key.apply(lambda s: sorted(set(s))).to_dict()
    hc = []
    for bk, g in T.groupby("block", sort=False):
        cnt = {}
        for smi in g.IL_SMILES:
            for k in qk.get(smi, []): cnt[k] = cnt.get(k, 0) + 1
        for ix, smi in zip(g.index, g.IL_SMILES):
            ks = qk.get(smi, [])
            hc.append((ix, max(ks, key=lambda k: (cnt[k], k)) if ks else None))
    T["headcore"] = pd.Series(dict(hc))
    T["headcore"] = [None if c is None or (T.loc[i, "headcore"] is not None and False) else f"{b}#{c}" for i, (b, c) in enumerate(zip(T.block, T.headcore))]
    # (c2) tailcore
    smis = sorted(set(T.IL_SMILES))
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        tc = dict(zip(smis, p.map(tail_core, smis, chunksize=200)))
    T["tailcore"] = [f"{b}#{tc[s]}" if tc[s] not in ("", "NOTAIL") else None for b, s in zip(T.block, T.IL_SMILES)]
    T["headcore"] = [None if h is None or str(h).endswith("#None") else h for h in T.headcore]
    T["prefix"] = [None if p is None else f"{b}#{p}" for b, p in zip(T.block, T.prefix)]
    T[["arm", "block", "IL_SMILES", "lab", "exp", "prefix", "bu60", "bu70", "headcore", "tailcore"]].to_csv(
        os.path.join(U.R, "u01_series_labels.csv.gz"), index=False, compression="gzip")
    # coverage
    cov = []
    for dn in U.SERIES_DEFS:
        for (arm, bk), g in T.groupby(["arm", "block"]):
            s = g[dn].dropna(); vc = s.value_counts()
            cov.append(dict(arm=arm, block=bk, lab=g.lab.iloc[0], defn=dn, n_lipids=len(g), n_assigned=len(s), n_series=len(vc),
                            n_series_ge5=int((vc >= 5).sum()), n_in_series_ge5=int(vc[vc >= 5].sum()), median_size=float(vc.median()) if len(vc) else np.nan))
    cov = pd.DataFrame(cov); cov.to_csv(os.path.join(U.R, "u01_coverage.csv"), index=False)
    print(cov.groupby(["arm", "defn"]).agg(blocks=("block", "size"), blocks_with_ge5=("n_series_ge5", lambda s: int((s > 0).sum())),
                                           lipids=("n_lipids", "sum"), in_series_ge5=("n_in_series_ge5", "sum"), series_ge5=("n_series_ge5", "sum")).to_string())
    # agreement between definitions (ARI on lipids assigned in both), per arm
    from sklearn.metrics import adjusted_rand_score as ari, adjusted_mutual_info_score
    lines = []
    for arm, g in T.groupby("arm"):
        for a in range(len(U.SERIES_DEFS)):
            for b in range(a + 1, len(U.SERIES_DEFS)):
                da, db = U.SERIES_DEFS[a], U.SERIES_DEFS[b]
                m = g[da].notna() & g[db].notna()
                # restrict to series >=5 under both
                ca = g[da][m].map(g[da][m].value_counts()); cb = g[db][m].map(g[db][m].value_counts())
                mm = (ca >= 5) & (cb >= 5)
                if mm.sum() < 30:
                    lines.append(f"{arm} {da} vs {db}: n_both={int(m.sum())} n_both_series>=5={int(mm.sum())} ARI=NA"); continue
                lines.append(f"{arm} {da} vs {db}: n_both={int(m.sum())} n_both_series>=5={int(mm.sum())} ARI(all assigned)={ari(g[da][m], g[db][m]):.3f} ARI(ser>=5)={ari(g[da][m][mm], g[db][m][mm]):.3f}")
    # lipid-pair agreement: of pairs in same series under A (>=5), fraction also same under B
    for arm, g in T.groupby("arm"):
        for da in U.SERIES_DEFS:
            for db in U.SERIES_DEFS:
                if da == db: continue
                tot = same = 0
                for bk, gb in g.groupby("block"):
                    ga = gb[da]; gbb = gb[db]
                    ca = ga.map(ga.value_counts()); mk = ga.notna() & (ca >= 5)
                    if mk.sum() < 5: continue
                    sub = gb[mk]
                    for s, gs in sub.groupby(da):
                        v = gs[db]
                        # pairs: n choose 2 of those assigned
                        vv = v.dropna()
                        npair = len(gs) * (len(gs) - 1) // 2
                        tot += npair
                        vc = vv.value_counts(); same += int((vc * (vc - 1) // 2).sum())
                lines.append(f"PAIRAGREE {arm}: P(same {db} | same {da} series>=5) = {same/tot if tot else float('nan'):.3f} over {tot} pairs")
    open(os.path.join(U.R, "u01_agreement.txt"), "w").write("\n".join(lines))
    print("\n".join(lines)); print("done", round(time.time() - t0), "s")
