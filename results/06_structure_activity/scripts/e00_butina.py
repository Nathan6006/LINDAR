"""E00: Butina clusters (count ECFP4 r=2, 2048 folded bits, count Tanimoto) over all ionizable lipids in the corpus,
at similarity cutoffs 0.5/0.6/0.7. Own greedy Butina on sparse neighbour lists (rdkit.ML.Cluster.Butina needs a dense
O(N^2) distance list; 21.6k lipids -> 234M entries). Same algorithm: order points by neighbour count (desc, ties by
index), the first unassigned point becomes a centroid and takes all its unassigned neighbours with sim >= cutoff.
Output outputs/cache/e00_clusters.csv.gz (IL_SMILES, cl50, cl60, cl70, n at each)."""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
import p3lib
RDLogger.DisableLog("rdApp.*")
CUTS = (0.5, 0.6, 0.7)
smis = sorted(set(p3lib.both().IL_SMILES) - {""})
_gen = G.GetMorganGenerator(radius=2, fpSize=2048)
FPS = [_gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in smis]


def work(rng):
    out = []
    for i in range(*rng):
        sim = np.array(DataStructs.BulkTanimotoSimilarity(FPS[i], FPS))
        out.append([np.flatnonzero(sim >= c).astype(np.int32) for c in CUTS])   # includes self
    return out


if __name__ == "__main__":
    t0 = time.time(); N = len(smis)
    chunks = [(a, min(a + 200, N)) for a in range(0, N, 200)]
    with Pool(int(os.environ.get("P3_NPROC", os.cpu_count()))) as p:
        res = p.map(work, chunks, chunksize=1)
    nb = [x for r in res for x in r]
    print("neighbour lists", time.time() - t0)
    out = pd.DataFrame({"IL_SMILES": smis})
    for k, c in enumerate(CUTS):
        lists = [n[k] for n in nb]
        deg = np.array([len(l) for l in lists])
        order = np.lexsort((np.arange(N), -deg))
        lab = -np.ones(N, int); cid = 0
        for i in order:
            if lab[i] >= 0: continue
            m = lists[i]; m = m[lab[m] < 0]
            lab[m] = cid; lab[i] = cid; cid += 1
        out[f"cl{int(c*100)}"] = lab
        sz = pd.Series(lab).map(pd.Series(lab).value_counts())
        print(c, "clusters", cid, "singletons", int((pd.Series(lab).value_counts() == 1).sum()), "largest", int(pd.Series(lab).value_counts().max()))
    out.to_csv(os.path.join(p3lib.OUT, "e00_clusters.csv.gz"), index=False, compression="gzip")
    print("done", time.time() - t0)
