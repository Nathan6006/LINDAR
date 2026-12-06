"""F01: global Butina clusters of every IL_SMILES in the corpus (21,642) on COUNT ECFP4 (radius 2, 2048 hashed bits,
Tanimoto on counts), at Tanimoto SIMILARITY cutoffs 0.5, 0.6, 0.7 (neighbour = Tanimoto >= cutoff, i.e. distance <= 1-cutoff; cluster = centroid + unassigned
neighbours; columns cl05/cl06/cl07). A first run read the cutoffs as DISTANCES (sim>=0.4/0.3) and gave 148/54 giant clusters (max 12k/17k): discarded.
Implementation: RDKit's Butina algorithm re-implemented over sparse neighbour lists (rdkit.ML.Cluster.Butina needs a dense
flat 233M-element distance list). Validated here against rdkit.ML.Cluster.Butina.ClusterData on a 1,500-molecule subsample.
Output: outputs/cache/f01_clusters.csv.gz  (IL_SMILES, cl06, cl07, size06, size07)  -- Murcko is NOT used (acyclic lipids)."""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import p3lib
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.ML.Cluster import Butina
from multiprocessing import Pool
RDLogger.DisableLog("rdApp.*")
SM = sorted(set(p3lib.both().IL_SMILES) - {""})
gen = G.GetMorganGenerator(radius=2, fpSize=2048)
FPS = [gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in SM]
CUTS = (0.5, 0.6, 0.7)

def work(i):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(FPS[i], FPS[i + 1:]), dtype=np.float32) if i + 1 < len(FPS) else np.array([], np.float32)
    out = {}
    for c in CUTS:
        j = np.nonzero(sims >= c - 1e-6)[0] + i + 1
        out[c] = j.astype(np.int32)
    return i, out

def butina(nbr, n):
    order = sorted(range(n), key=lambda i: (-len(nbr[i]), -i))  # rdkit: sort (len, idx) descending
    cl = -np.ones(n, int); k = 0
    for i in order:
        if cl[i] >= 0: continue
        cl[i] = k
        for j in nbr[i]:
            if cl[j] < 0: cl[j] = k
        k += 1
    return cl

def nbr_lists(pairs, n):
    nb = [[] for _ in range(n)]
    for i, js in pairs:
        for j in js:
            nb[i].append(int(j)); nb[int(j)].append(i)
    return nb

if __name__ == "__main__":
    t = time.time()
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = p.map(work, range(len(SM)), chunksize=50)
    print("pairs done", time.time() - t)
    out = pd.DataFrame({"IL_SMILES": SM})
    for c in CUTS:
        nb = nbr_lists([(i, o[c]) for i, o in res], len(SM))
        cl = butina(nb, len(SM)); tag = f"{int(round(c*10)):02d}"
        out["cl" + tag] = cl
        out["size" + tag] = pd.Series(cl).map(pd.Series(cl).value_counts()).values
        print(f"cut {c}: {cl.max()+1} clusters, singletons {(out['size'+tag]==1).sum()}, max size {out['size'+tag].max()}")
    # validation vs rdkit's Butina on a subsample
    rng = np.random.default_rng(0); sub = sorted(rng.choice(len(SM), 1500, replace=False))
    dist = []
    for a in range(1, len(sub)):
        s = DataStructs.BulkTanimotoSimilarity(FPS[sub[a]], [FPS[sub[b]] for b in range(a)])
        dist.extend([1 - x for x in s])
    for c in CUTS:
        ref = Butina.ClusterData(dist, len(sub), 1 - c, isDistData=True, reordering=False)
        refsz = sorted(len(x) for x in ref)
        # mine on subsample
        P = [(a, np.array([b for b in range(a + 1, len(sub)) if DataStructs.TanimotoSimilarity(FPS[sub[a]], FPS[sub[b]]) >= c - 1e-6], int)) for a in range(len(sub))]
        mine = butina(nbr_lists(P, len(sub)), len(sub)); mysz = sorted(np.bincount(mine))
        print(f"validation cut {c}: rdkit {len(ref)} clusters, mine {len(mysz)}; sorted size vectors equal: {refsz == mysz}")
    out.to_csv(os.path.join(p3lib.OUT, "f01_clusters.csv.gz"), index=False, compression="gzip")
    print(out.shape, os.path.getsize(os.path.join(p3lib.OUT, "f01_clusters.csv.gz")) / 1e6, "MB", time.time() - t)
