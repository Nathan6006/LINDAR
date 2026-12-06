"""R05: OWN matched-pair edits for the three contested architecture variables, built from the r_arch parse.
 (U) UNSATURATION: hydrogenate one/all tail C=C bonds (RDKit bond edit, stereo stripped) -> look the analog up in the SAME block.
 (B) BRANCHING: same head scaffold (tail domains cut and replaced by a dummy) and same per-domain (attach, n_C, n_C=C) signature,
     differing only in branching (domain branched vs linear isomer).
 (O) ESTER ORIENTATION: flip one ester group R1-C(=O)-O-R2 -> R1-O-C(=O)-R2 (exact isomer) and look it up in the SAME block.
Pair delta = value(edited-class member) - value(partner), z and within-block percentile. Lab-level aggregation under three
weightings (lab-equal RE; pair-pooled with lab bootstrap; library-equal), LOLO, drop-top-2-labs, audit-clean / no-caveat / chem-only.
Outputs outputs/cache/r05_pairs_<U|B|O>.csv.gz, outputs/cache/r05_summary.csv."""
import sys, os, itertools, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
import r_common as R, r_arch, p3lib

def nostereo(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)

_NK = {}
def nk(smi):
    if smi not in _NK: _NK[smi] = nostereo(smi)
    return _NK[smi]

def tail_domains(m):
    """return list of dicts(atoms:set, root attach info) for tail domains (>=6 C, leaf)."""
    inC, comps = r_arch._domains(m)
    acyl = r_arch._acyl_carbons(m)
    out = []
    for comp in comps:
        cs = set(comp)
        if len(cs) < 6: continue
        leaf = False
        for u in comp:
            at = m.GetAtomWithIdx(u)
            dn = [n for n in at.GetNeighbors() if n.GetIdx() in cs]
            non = [n for n in at.GetNeighbors() if n.GetIdx() not in cs and not (n.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, n.GetIdx()).GetBondTypeAsDouble() == 2)]
            if len(dn) <= 1 and all(n.GetSymbol() == "F" for n in non) and u not in acyl: leaf = True; break
        if leaf: out.append(cs)
    return out

def hydrogenations(smi):
    """list of (nostereo SMILES of analog, n_cc_removed=1, bond_idx) for each tail C=C; plus fully saturated analog."""
    m = Chem.MolFromSmiles(smi)
    doms = tail_domains(m)
    cc = []
    for b in m.GetBonds():
        if b.GetBondTypeAsDouble() == 2 and any(b.GetBeginAtomIdx() in d and b.GetEndAtomIdx() in d for d in doms):
            cc.append(b.GetIdx())
    res = []
    for bi in cc:
        rw = Chem.RWMol(m)
        b = rw.GetBondWithIdx(bi); b.SetBondType(Chem.BondType.SINGLE); b.SetStereo(Chem.BondStereo.STEREONONE)
        try:
            Chem.SanitizeMol(rw); Chem.RemoveStereochemistry(rw); res.append((Chem.MolToSmiles(rw), 1))
        except Exception:
            pass
    full = None
    if len(cc) > 1:
        rw = Chem.RWMol(m)
        for bi in cc:
            b = rw.GetBondWithIdx(bi); b.SetBondType(Chem.BondType.SINGLE); b.SetStereo(Chem.BondStereo.STEREONONE)
        try:
            Chem.SanitizeMol(rw); Chem.RemoveStereochemistry(rw); full = Chem.MolToSmiles(rw)
        except Exception:
            pass
    return len(cc), res, full

RXN_FLIP = AllChem.ReactionFromSmarts("[#6:1][CX3:2](=[O:3])[OX2:4][#6:5]>>[#6:1][O:4][C:2](=[O:3])[#6:5]")
def flips(smi):
    m = Chem.MolFromSmiles(smi)
    n_est = len(m.GetSubstructMatches(Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]")))
    out = set()
    for ps in RXN_FLIP.RunReactants((m,)):
        p = ps[0]
        try:
            Chem.SanitizeMol(p); Chem.RemoveStereochemistry(p); out.add(Chem.MolToSmiles(p))
        except Exception:
            pass
    return n_est, out

def scaffold_key(smi):
    """cut tail domains (and their carbonyl O) and replace by one dummy per domain attached to every attach neighbour. returns (key, [domain sigs])."""
    m = Chem.MolFromSmiles(smi)
    doms = tail_domains(m)
    if not doms: return None, []
    acyl = r_arch._acyl_carbons(m)
    rw = Chem.RWMol(m)
    remove = set(); links = []
    sigs = []
    for cs in doms:
        carbO = set()
        att = []
        for u in cs:
            at = m.GetAtomWithIdx(u)
            for nb in at.GetNeighbors():
                if nb.GetIdx() in cs: continue
                if nb.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, nb.GetIdx()).GetBondTypeAsDouble() == 2 and u in acyl:
                    carbO.add(nb.GetIdx())
                else:
                    att.append(nb.GetIdx())
        remove |= cs | carbO
        links.append(att)
        nC = len(cs)
        nd = sum(1 for b in m.GetBonds() if b.GetBeginAtomIdx() in cs and b.GetEndAtomIdx() in cs and b.GetBondTypeAsDouble() == 2)
        # branching descriptors: count of in-domain degree>=3 nodes
        nbr = sum(1 for u in cs if sum(1 for n in m.GetAtomWithIdx(u).GetNeighbors() if n.GetIdx() in cs) >= 3)
        nacyl = sum(1 for u in cs if u in acyl)
        sigs.append((nC, nd, nbr, nacyl, len(att)))
    # add dummies
    new = {}
    for i, att in enumerate(links):
        d = rw.AddAtom(Chem.Atom(0))
        for a in att:
            if a not in remove: rw.AddBond(d, a, Chem.BondType.SINGLE)
    for a in sorted(remove, reverse=True):
        rw.RemoveAtom(a)
    try:
        sm = Chem.MolToSmiles(rw)
    except Exception:
        return None, []
    return sm, sigs

def build_pairs(arm, coh):
    t = R.lipid_tab(arm, coh)
    t = t[t.has_tail == 1].copy()
    t["nk"] = t.IL_SMILES.map(nk)
    # collapse stereo variants within block
    t["pct"] = t.groupby("eblock").value.rank(pct=True)
    g = t.groupby(["eblock", "nk"]).agg(value=("value", "mean"), pct=("pct", "mean"), lab=("lab", "first"), exp=("exp", "first"), fam=("fam", "first"),
                                        n_dbl=("n_dbl", "first"), HA=("HA", "first"), tail_C=("tail_C", "first"), smi=("IL_SMILES", "first"),
                                        n_ester_link=("n_ester_link", "first"), link_mode=("link_mode", "first"), cl60=("cl60", "first"), caveat=("caveat", "max")).reset_index()
    return t, g

def unsat_pairs(arm, coh):
    t, g = build_pairs(arm, coh)
    idx = {(r.eblock, r.nk): r for r in g.itertuples()}
    rows = []
    cache = {}
    for r in g.itertuples():
        if r.n_dbl < 1: continue
        if r.smi not in cache: cache[r.smi] = hydrogenations(r.smi)
        n_cc, singles, full = cache[r.smi]
        for a, _ in singles:
            q = idx.get((r.eblock, a))
            if q is not None:
                rows.append(dict(arm=arm, cohort=coh, block=r.eblock, lab=r.lab, exp=r.exp, fam=r.fam, cls=f"{int(n_cc)}v{int(n_cc)-1}", step="single",
                                 nL=int(n_cc), nA=int(n_cc) - 1, dz=r.value - q.value, dpct=r.pct - q.pct, smi_L=r.smi, smi_A=q.smi, dHA=r.HA - q.HA, cl60=r.cl60))
        if full is not None and n_cc > 1:
            q = idx.get((r.eblock, full))
            if q is not None:
                rows.append(dict(arm=arm, cohort=coh, block=r.eblock, lab=r.lab, exp=r.exp, fam=r.fam, cls=f"{int(n_cc)}v0", step="full",
                                 nL=int(n_cc), nA=0, dz=r.value - q.value, dpct=r.pct - q.pct, smi_L=r.smi, smi_A=q.smi, dHA=r.HA - q.HA, cl60=r.cl60))
    P = pd.DataFrame(rows)
    # 'single' for n=1 is the 1v0 class; make 1v0 'full' as well
    if len(P):
        P.loc[(P.cls == "1v0"), "step"] = "full"
    return P

def orient_pairs(arm, coh):
    t, g = build_pairs(arm, coh)
    idx = {(r.eblock, r.nk): r for r in g.itertuples()}
    rows = []
    for r in g.itertuples():
        if r.n_ester_link < 1: continue
        n_est, fl = flips(r.smi)
        for a in fl:
            if a == r.nk: continue
            q = idx.get((r.eblock, a))
            if q is not None:
                rows.append(dict(arm=arm, cohort=coh, block=r.eblock, lab=r.lab, exp=r.exp, fam=r.fam, n_ester=n_est, link_L=r.link_mode, link_A=q.link_mode,
                                 dz=r.value - q.value, dpct=r.pct - q.pct, smi_L=r.smi, smi_A=q.smi, dHA=r.HA - q.HA, tailC_L=r.tail_C, cl60=r.cl60))
    P = pd.DataFrame(rows)
    # each unordered pair appears twice (L->A and A->L): keep the one where the L is alkoxy-dominant (link_mode ester_alkoxy) else canonical order
    if len(P):
        P["a"] = np.minimum(P.smi_L, P.smi_A); P["b"] = np.maximum(P.smi_L, P.smi_A)
        P = P.sort_values("smi_L").drop_duplicates(["block", "a", "b"])
    return P

def branch_pairs(arm, coh):
    t, g = build_pairs(arm, coh)
    keys = {}
    for r in g.itertuples():
        if r.smi not in keys: keys[r.smi] = scaffold_key(r.smi)
    g["sk"] = g.smi.map(lambda s: keys[s][0]); g["sig"] = g.smi.map(lambda s: tuple(sorted(keys[s][1])))
    g = g[g.sk.notna()]
    g["sig_nobr"] = g.sig.map(lambda s: tuple(sorted((x[0], x[1], x[3], x[4]) for x in s)))
    g["nbr"] = g.sig.map(lambda s: sum(x[2] for x in s))
    rows = []
    for (bk, sk, sn), grp in g.groupby(["eblock", "sk", "sig_nobr"]):
        if len(grp) < 2: continue
        grp = grp.reset_index(drop=True)
        for i in range(len(grp)):
            for j in range(len(grp)):
                if grp.nbr[i] > grp.nbr[j] and grp.smi[i] != grp.smi[j]:
                    rows.append(dict(arm=arm, cohort=coh, block=bk, lab=grp.lab[i], exp=grp.exp[i], fam=grp.fam[i], nbr_L=int(grp.nbr[i]), nbr_A=int(grp.nbr[j]),
                                     dz=grp.value[i] - grp.value[j], dpct=grp.pct[i] - grp.pct[j], smi_L=grp.smi[i], smi_A=grp.smi[j], dHA=grp.HA[i] - grp.HA[j], cl60=grp.cl60[i]))
    return pd.DataFrame(rows)

def summarize(P, col, min_pairs=3, sd_floor=0.35):
    if P is None or len(P) == 0: return dict(K=0)
    bl = []
    for bk, g in P.groupby("block"):
        if len(g) < min_pairs: continue
        sd = max(g[col].std(ddof=1), sd_floor)
        bl.append(dict(block=bk, lab=g.lab.iloc[0], rho=np.nan, n=len(g), nn=len(g), beta=g[col].mean(), se=sd / np.sqrt(len(g))))
    if not bl: return dict(K=0)
    b = pd.DataFrame(bl)
    s = R.summarize(b, "beta")
    Pb = P[P.block.isin(b.block)]
    s["n_pairs"] = int(len(Pb)); s["n_lipids_L"] = int(Pb.smi_L.nunique()); s["n_lib"] = int(Pb.fam.nunique()); s["n_exp"] = int(Pb.exp.nunique())
    labn = Pb.groupby("lab").size(); s["max_lab_share"] = float(labn.max() / labn.sum()); s["top2_lab_share"] = float(labn.nlargest(2).sum() / labn.sum())
    s["pair_pooled_mean"] = float(Pb[col].mean())
    # lab-cluster bootstrap of the pair-pooled mean
    rng = np.random.RandomState(1)
    labs = list(Pb.lab.unique()); byl = {l: Pb[Pb.lab == l][col].values for l in labs}
    bs = []
    for _ in range(400):
        pick = rng.choice(labs, len(labs)); v = np.concatenate([byl[l] for l in pick]); bs.append(v.mean())
    s["pooled_boot_lo"], s["pooled_boot_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    lib = Pb.groupby("fam")[col].mean(); s["library_equal_mean"] = float(lib.mean())
    labm = Pb.groupby("lab")[col].mean(); s["lab_equal_mean"] = float(labm.mean())
    s["per_lab"] = ";".join(f"{l}:{v:+.2f}({len(byl[l])})" for l, v in labm.items())
    # drop the two biggest labs
    top2 = labn.nlargest(2).index.tolist()
    rest = Pb[~Pb.lab.isin(top2)]
    s["drop_top2_lab_equal_mean"] = float(rest.groupby("lab")[col].mean().mean()) if rest.lab.nunique() else np.nan
    s["drop_top2_nlabs"] = int(rest.lab.nunique())
    return s

if __name__ == "__main__":
    out = {"U": [], "B": [], "O": []}
    for arm in ("vitro", "vivo"):
        for coh in ("all", "clean", "nocav", "chem"):
            for k, fn in (("U", unsat_pairs), ("O", orient_pairs), ("B", branch_pairs)):
                P = fn(arm, coh); out[k].append(P); print(arm, coh, k, len(P), flush=True)
    rows = []
    for k in out:
        P = pd.concat([x for x in out[k] if len(x)], ignore_index=True)
        P.to_csv(os.path.join(R.RES, f"r05_pairs_{k}.csv.gz"), index=False, compression="gzip")
        classcol = {"U": "cls", "O": None, "B": None}[k]
        for (arm, coh), g in P.groupby(["arm", "cohort"]):
            subsets = {"all": g}
            if k == "U":
                for c, gg in g.groupby("cls"): subsets[f"cls_{c}"] = gg
                subsets["single_steps"] = g[g.step == "single"]
                subsets["to_saturated"] = g[(g.step == "full")]
                subsets["to_saturated_mono_only"] = g[g.cls == "1v0"]
            if k == "O":
                subsets["one_ester_total"] = g[g.n_ester == 1]
                subsets["multi_ester"] = g[g.n_ester > 1]
            if k == "B":
                subsets["one_branched_dom_diff"] = g[(g.nbr_L - g.nbr_A) == 1]
                subsets["nbr_diff_ge2"] = g[(g.nbr_L - g.nbr_A) >= 2]
            for sn, gg in subsets.items():
                for col in ("dpct", "dz"):
                    s = summarize(gg, col)
                    if s.get("K", 0) == 0: continue
                    rows.append(dict(kind=k, arm=arm, cohort=coh, subset=sn, unit=col, **{kk: s.get(kk) for kk in s if kk not in ("labs",)}))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(R.RES, "r05_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S[(S.cohort == "all") & (S.unit == "dpct")][["kind", "arm", "subset", "K", "n_pairs", "n_lib", "n_exp", "est", "lo", "hi", "p", "labs_pos", "labs_neg", "pair_pooled_mean", "lab_equal_mean", "library_equal_mean", "top2_lab_share", "drop_top2_lab_equal_mean"]].round(3).to_string())
