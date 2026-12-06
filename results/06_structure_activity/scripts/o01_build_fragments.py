"""O01: build the fragment-by-lipid count matrix for every lipid in the corpus (flat = stereo-stripped parent).
Outputs (results/): o01_lipids.csv.gz (IL_SMILES -> flat), o01_fragmat.npz (CSR counts), o01_fragmeta.csv.gz (key, vocab, name,
n_lipids), o01_build.log.  Fragments kept if present in >=30 flat lipids (support filter proper is applied per arm in o02).
usage: python3 -I o01_build_fragments.py
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.sparse as sp
from collections import defaultdict
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib, o_frag

RES = p3lib.OUT

def flat(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)

def work(s):
    try:
        return o_frag.one(s)
    except Exception as e:
        return {"smi": s, "fail": repr(e)[:200]}

if __name__ == "__main__":
    t0 = time.time()
    il = sorted(set(p3lib.both()["IL_SMILES"]) - {""})
    mp = pd.DataFrame({"IL_SMILES": il}); mp["flat"] = [flat(s) for s in il]
    mp = mp.dropna()
    mp.to_csv(os.path.join(RES, "o01_lipids.csv.gz"), index=False)
    fl = sorted(set(mp.flat))
    print("IL_SMILES", len(il), "flat", len(fl), flush=True)
    nproc = int(os.environ.get("P3_NPROC", os.environ.get("ONPROC", "4")))
    with Pool(nproc) as pool:
        out = []
        for i, r in enumerate(pool.imap(work, fl, chunksize=50)):
            out.append(r)
            if i % 2000 == 0: print(i, round(time.time() - t0), flush=True)
    fails = [r for r in out if "fail" in r]
    n_to = sum(1 for r in out if r.get("recap_timeout"))
    print("fails", len(fails), "recap timeouts", n_to, flush=True)
    colid = {}; names = {}; rows = []; cols = []; vals = []
    for i, r in enumerate(out):
        if "feats" not in r: continue
        for k, v in r["feats"].items():
            j = colid.setdefault(k, len(colid)); rows.append(i); cols.append(j); vals.append(v)
        for k, v in r["names"].items(): names.setdefault(k, v)
    X = sp.csr_matrix((np.array(vals, dtype=np.int16), (rows, cols)), shape=(len(fl), len(colid)))
    nl = np.asarray((X > 0).sum(0)).ravel()
    inv0 = {j: k for k, j in colid.items()}
    isnamed = np.array([inv0[j].split(':')[0] in ('FG', 'TM') for j in range(len(inv0))])
    keep = np.where((nl >= 30) | (isnamed & (nl >= 5)))[0]
    inv = {j: k for k, j in colid.items()}
    X = X[:, keep]
    meta = pd.DataFrame({"key": [inv[j] for j in keep], "n_lipids": nl[keep]})
    meta["vocab"] = meta.key.str.split(":").str[0]
    meta["name"] = [names.get(k) or k.split(":", 1)[1] for k in meta.key]
    meta.to_csv(os.path.join(RES, "o01_fragmeta.csv.gz"), index=False)
    sp.save_npz(os.path.join(RES, "o01_fragmat.npz"), X, compressed=True)
    pd.DataFrame({"flat": fl, "recap_timeout": [bool(r.get("recap_timeout")) for r in out], "fail": [r.get("fail", "") for r in out]}).to_csv(
        os.path.join(RES, "o01_flat_index.csv.gz"), index=False)
    print(meta.vocab.value_counts().to_string())
    print("matrix", X.shape, "nnz", X.nnz, "time", round(time.time() - t0), flush=True)
