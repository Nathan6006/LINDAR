"""Per-molecule structural features for Part 3, computed from IL_SMILES with RDKit (pinned 2025.9.6).
Everything is a graph computation; none is a measurement. Definitions are in DEFS below and are the
only definitions any Part 3 report may use.
"""
import os, sys, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(__file__))
import p3lib

P = lambda s: Chem.MolFromSmarts(s)
BASIC_N = P("[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O]);!$(N#*);!$(N=*);!$([N]-C=C-C=O)]")
SMARTS = {
    "n_ester": "[CX3](=O)[OX2][#6]", "n_amide": "[CX3](=O)[NX3]", "n_carbonate": "[OX2][CX3](=O)[OX2]",
    "n_carbamate": "[NX3][CX3](=O)[OX2]", "n_urea": "[NX3][CX3](=O)[NX3]", "n_disulfide": "SS",
    "n_hydroxyl": "[OX2H][CX4]", "n_ether": "[OD2;!$(O-C=O)]([CX4])[CX4]", "n_thioether": "[SD2]([#6])[#6]",
    "n_acrylate_ester": "C=CC(=O)O", "n_aromatic_N": "[n]", "n_imidazole": "c1ncc[nH0]1",
    "n_piperazine": "N1CCNCC1", "n_piperidine": "[NX3]1CCCCC1", "n_pyrrolidine": "[NX3]1CCCC1",
    "n_morpholine": "N1CCOCC1", "n_quat": "[N+;!$(N=*);!$(N-[O-])]", "n_guanidine": "NC(=N)N",
    "n_cc_double": "[CX3]=[CX3]", "n_cc_triple": "C#C", "n_halogen": "[F,Cl,Br,I]",
    "n_primary_amine": "[NX3;H2][CX4]", "n_secondary_amine": "[NX3;H1]([CX4])[CX4]",
    "n_tertiary_amine": "[NX3;H0]([CX4])([CX4])[CX4]",
}
SM = {k: P(v) for k, v in SMARTS.items()}


def chains(m):
    """Acyclic carbon-only connected components ('segments'; ring atoms excluded). A segment is a
    TAIL DOMAIN if it contains >=1 terminal carbon (a carbon with no heteroatom neighbour and exactly one
    in-segment neighbour, i.e. a CH3/=CH2 chain end) and >=6 carbons; otherwise it is a SPACER.
    For each domain: n carbons, longest path, branch points (in-segment degree>=3), C=C count, and
    n_arms6 = number of end-to-branch arms with >=6 carbons (real chains, vs methyl/ethyl branches)."""
    ri = m.GetRingInfo()
    keep = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and not ri.NumAtomRings(a.GetIdx())]
    ks = set(keep); seen = set(); comps = []
    for s in keep:
        if s in seen: continue
        st = [s]; comp = []; seen.add(s)
        while st:
            u = st.pop(); comp.append(u)
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in ks and v not in seen: seen.add(v); st.append(v)
        comps.append(comp)
    out = []
    for comp in comps:
        cs = set(comp)
        def cn(u): return [nb.GetIdx() for nb in m.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() in cs]
        deg = {u: len(cn(u)) for u in comp}
        ends = [u for u in comp if deg[u] == 1 and all(nb.GetSymbol() == "C" for nb in m.GetAtomWithIdx(u).GetNeighbors())]
        def far(src):
            dist = {src: 0}; q = [src]
            for u in q:
                for v in cn(u):
                    if v not in dist: dist[v] = dist[u] + 1; q.append(v)
            w = max(dist, key=dist.get); return w, dist[w] + 1
        a, _ = far(comp[0]); _, L = far(a)
        dbl = sum(1 for b in m.GetBonds() if b.GetBeginAtomIdx() in cs and b.GetEndAtomIdx() in cs and b.GetBondTypeAsDouble() == 2)
        arms = 0
        for e in ends:
            length = 1; prev = e; cur = cn(e)[0] if cn(e) else None
            while cur is not None and deg[cur] == 2:
                length += 1; nxt = [x for x in cn(cur) if x != prev]; prev, cur = cur, nxt[0]
            if cur is not None and deg[cur] == 1: length += 1  # reached the other end
            if length >= 6: arms += 1
        out.append(dict(n=len(comp), longest=L, branches=sum(1 for u in comp if deg[u] >= 3), dbl=dbl,
                        ends=len(ends), arms6=arms, tail=(len(ends) >= 1 and len(comp) >= 6)))
    return out


def features(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    f = {}
    for k, p in SM.items(): f[k] = len(m.GetSubstructMatches(p))
    bn = [x[0] for x in m.GetSubstructMatches(BASIC_N)]
    f["n_basic_N"] = len(bn)
    allseg = chains(m)
    ch = [c for c in allseg if c["tail"]]
    ch.sort(key=lambda c: -c["n"])
    f["spacer_total_C"] = sum(c["n"] for c in allseg if not c["tail"])
    f["n_tail_arms6"] = sum(c["arms6"] for c in ch)
    f["n_tails"] = len(ch)
    f["tail_total_C"] = sum(c["n"] for c in ch)
    f["tail_max_len"] = ch[0]["longest"] if ch else 0
    f["tail_min_len"] = min(c["longest"] for c in ch) if ch else 0
    f["tail_mean_len"] = float(np.mean([c["longest"] for c in ch])) if ch else 0.0
    f["tail_len_sd"] = float(np.std([c["longest"] for c in ch])) if len(ch) > 1 else 0.0
    f["tail_branch_pts"] = sum(c["branches"] for c in ch)
    f["tail_branched"] = int(any(c["branches"] > 0 for c in ch))
    f["tail_dbl_total"] = sum(c["dbl"] for c in ch)
    f["tail_unsat_frac"] = (f["tail_dbl_total"] / f["tail_total_C"]) if f["tail_total_C"] else 0.0
    f["tail_longest_over_total"] = (f["tail_max_len"] / f["tail_total_C"]) if f["tail_total_C"] else np.nan
    hv = m.GetNumHeavyAtoms()
    # added 2026-11-24 after stream B: 1,669 lipids have no acyclic >=6C domain with a methyl end (butyl
    # amines, cyclododecyl/ring hydrophobes). tail_* = 0 for them is by DEFINITION, not tail-less chemistry.
    f["has_tail"] = int(len(ch) > 0)
    f["hydrophobic_C_nohet"] = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C" and not a.GetIsAromatic()
                                   and all(n.GetSymbol() in ("C", "H") for n in a.GetNeighbors()))
    f["heavy"] = hv
    f["head_heavy"] = hv - f["tail_total_C"]            # everything not in a hydrophobic segment
    f["tail_C_frac"] = f["tail_total_C"] / hv
    f["tail_C_per_basicN"] = f["tail_total_C"] / f["n_basic_N"] if f["n_basic_N"] else np.nan
    f["tails_per_basicN"] = f["n_tails"] / f["n_basic_N"] if f["n_basic_N"] else np.nan
    # topological geometry of the amine
    dm = Chem.GetDistanceMatrix(m)
    est = [x[0] for x in m.GetSubstructMatches(SM["n_ester"])] if False else [a.GetIdx() for a in m.GetAtoms()]
    ester_c = [x[0] for x in m.GetSubstructMatches(P("[CX3](=O)[OX2][#6]"))]
    amide_c = [x[0] for x in m.GetSubstructMatches(P("[CX3](=O)[NX3]"))]
    oh = [x[0] for x in m.GetSubstructMatches(P("[OX2H][CX4]"))]
    f["min_N_N_dist"] = float(min(dm[i][j] for i in bn for j in bn if i < j)) if len(bn) > 1 else np.nan
    f["min_N_ester_dist"] = float(min(dm[i][j] for i in bn for j in ester_c)) if bn and ester_c else np.nan
    f["min_N_amide_dist"] = float(min(dm[i][j] for i in bn for j in amide_c)) if bn and amide_c else np.nan
    f["min_N_OH_dist"] = float(min(dm[i][j] for i in bn for j in oh)) if bn and oh else np.nan
    # electron-withdrawing neighbours within 3 bonds of a basic N (pKa-lowering proxy)
    ewg = set(a for t in (ester_c, amide_c) for a in t)
    ewg |= {a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() in "OS" and a.GetDegree() == 1 and a.GetNeighbors()[0].GetIdx() in ewg}
    f["n_EWG_within3_of_N"] = int(sum(1 for i in bn for j in ewg if dm[i][j] <= 3))
    f["n_OH_within3_of_N"] = int(sum(1 for i in bn for j in oh if dm[i][j] <= 3))
    f["basic_N_with_beta_hetero"] = int(sum(1 for i in bn if any(
        m.GetAtomWithIdx(int(k)).GetSymbol() in ("O", "N", "S") and dm[i][int(k)] == 2 for k in range(m.GetNumAtoms()))))
    # N substituent classes
    f["n_N_with_hydroxyethyl"] = int(len(m.GetSubstructMatches(P("[NX3;!$(N-C=O)]CC[OX2H]"))))
    f["n_N_with_methyl"] = int(len(m.GetSubstructMatches(P("[NX3;!$(N-C=O)][CH3]"))))
    f["mean_branching_N"] = float(np.mean([m.GetAtomWithIdx(i).GetDegree() for i in bn])) if bn else np.nan
    f["is_cyclic_amine_head"] = int(any(m.GetAtomWithIdx(i).IsInRing() for i in bn))
    f["ring_N_basic"] = int(sum(1 for i in bn if m.GetAtomWithIdx(i).IsInRing()))
    f["frac_heteroatom"] = sum(1 for a in m.GetAtoms() if a.GetSymbol() not in ("C", "H")) / hv
    f["o_to_n"] = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "O") / max(1, f["n_basic_N"])
    return f


def build():
    smis = sorted(set(p3lib.both()["IL_SMILES"]) - {""})
    rows = []
    for s in smis:
        f = features(s)
        if f is None: continue
        f["IL_SMILES"] = s; rows.append(f)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    path = os.path.join(p3lib.OUT, "mol_features.csv.gz")
    df.to_csv(path, index=False, compression="gzip")
    print(df.shape, os.path.getsize(path) / 1e6, "MB")
    print(df.describe().T[["mean", "min", "max"]].round(2).to_string())
