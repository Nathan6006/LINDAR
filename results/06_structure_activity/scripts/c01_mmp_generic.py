"""C01 generic single-cut MMP index (own implementation on Chem.FragmentOnBonds; rdMMPA.FragmentMol was ~40 ms/mol).
For every molecule (flat SMILES, stereo removed) and every ACYCLIC single bond: split in two; each side may serve as
CONTEXT (>= CTX_MIN heavy atoms) with the other as VARIABLE fragment (<= VAR_MAX heavy atoms). Also 'hydrogen
replacement': every atom bearing H, context = molecule with a dummy [*] in place of one H, variable = [H].
Two molecules are a matched pair when they share the identical context string with different variable fragments.
Pair representation = the cut with the smallest (heavy(var_A)+heavy(var_B)); ties -> lexicographically smallest string.
Output: outputs/cache/c01_pairs_generic.csv.gz  (molA, molB, transformation 'L>>E', context, nvar, site, arm-agnostic).
Only pairs whose two molecules co-occur in >=1 block (either arm) are kept.  Orientation: L>>E is oriented so that
str(L) <= str(E); delta later = value(mol carrying E) - value(mol carrying L).
Parameters: VAR_MAX=12, CTX_MIN=15.
"""
import os, sys, time, itertools, collections
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib, c_common

VAR_MAX, CTX_MIN = 12, 15


def cuts(smi):
    m = Chem.MolFromSmiles(smi)
    out = []
    nh = m.GetNumHeavyAtoms()
    # bond cuts
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE: continue
        fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
        frs = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False)
        if len(frs) != 2: continue
        info = []
        for f in frs:
            hv = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 0)
            att = [a for a in f.GetAtoms() if a.GetAtomicNum() == 0][0]
            nb = att.GetNeighbors()[0]
            info.append((hv, f, nb.GetSymbol() + ("a" if nb.GetIsAromatic() else "")))
        for i in (0, 1):
            ch, cf, csite = info[i]; vh, vf, _ = info[1 - i]
            if ch >= CTX_MIN and vh <= VAR_MAX:
                try:
                    ctx = Chem.MolToSmiles(cf); var = Chem.MolToSmiles(vf)
                except Exception: continue
                out.append((ctx, var, vh, csite))
    # hydrogen replacement
    for a in m.GetAtoms():
        if a.GetTotalNumHs() == 0 or a.GetAtomicNum() == 1: continue
        rw = Chem.RWMol(m); d = rw.AddAtom(Chem.Atom(0)); rw.AddBond(a.GetIdx(), d, Chem.BondType.SINGLE)
        # keep valence bookkeeping consistent with fragment SMILES (one H fewer)
        at = rw.GetAtomWithIdx(a.GetIdx()); at.SetNumExplicitHs(0); at.SetNoImplicit(False)
        try:
            ctx = Chem.MolToSmiles(rw)
        except Exception: continue
        out.append((ctx, "[*][H]", 0, a.GetSymbol() + ("a" if a.GetIsAromatic() else "")))
    return out


def work(args):
    i, smi = args
    try:
        return i, cuts(smi)
    except Exception as e:
        return i, []


if __name__ == "__main__":
    t0 = time.time()
    # molecule universe + block membership
    cb = {}
    mols = set()
    for arm in ("vitro", "vivo"):
        d = c_common.rows(arm)
        for b, ms in d.groupby("block").mol.unique().items():
            cb[(arm, b)] = set(ms); mols |= set(ms)
    mols = sorted(mols)
    print("distinct flat molecules", len(mols), flush=True)
    idx = {s: i for i, s in enumerate(mols)}
    import multiprocessing as mp
    with mp.get_context('fork').Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = p.map(work, list(enumerate(mols)), chunksize=50)
    print("cuts done", time.time() - t0, flush=True)
    index = collections.defaultdict(list)
    ncut = 0
    for i, lst in res:
        for ctx, var, vh, site in lst:
            index[ctx].append((i, var, vh, site)); ncut += 1
    print("entries", ncut, "contexts", len(index), flush=True)
    mol_blocks = collections.defaultdict(set)
    for (arm, b), ms in cb.items():
        for s in ms: mol_blocks[idx[s]].add((arm, b))
    best = {}
    big = 0
    for ctx, lst in index.items():
        if len(lst) < 2: continue
        if len(lst) > 3000: big += 1; continue
        for (i, vi, hi, si), (j, vj, hj, sj) in itertools.combinations(lst, 2):
            if i == j or vi == vj: continue
            if not (mol_blocks[i] & mol_blocks[j]): continue
            # orient L<E
            if vi <= vj: a, b_, L, E, siz = i, j, vi, vj, hi + hj
            else: a, b_, L, E, siz = j, i, vj, vi, hi + hj
            key = (a, b_) if a < b_ else (b_, a)
            cand = (siz, L + ">>" + E, ctx, a, b_, si)
            if key not in best or cand[:2] < best[key][:2]:
                best[key] = cand
    print("pairs", len(best), "skipped_big_contexts", big, time.time() - t0, flush=True)
    rows = [dict(molL=mols[c[3]], molE=mols[c[4]], transformation=c[1], context=c[2], nvar=c[0], site=c[5])
            for c in best.values()]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(p3lib.OUT, "c01_pairs_generic.csv.gz"), index=False, compression="gzip")
    print(df.transformation.value_counts().head(40).to_string())
    print("file MB", os.path.getsize(os.path.join(p3lib.OUT, "c01_pairs_generic.csv.gz")) / 1e6)
