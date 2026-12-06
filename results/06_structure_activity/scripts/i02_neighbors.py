"""I02: one pass over all lipid pairs (count ECFP4, Morgan r=2, 2048, useCounts, Tanimoto) giving
  (b) Butina clusters at Tanimoto >=0.6 and >=0.7 (rdkit's algorithm: sort by (n_neighbours, index) descending; centroid takes
      all unassigned neighbours). rdkit.ML.Cluster.Butina needs a dense distance list (21.6k^2/2 = 234M); we reproduce its
      algorithm over sparse neighbour lists and VALIDATE it against rdkit.ML.Cluster.Butina.ClusterData on a random 1,500-lipid
      subsample (assert identical clusters) -- see outputs/cache/i02_butina_validation.json.
  (d) per lipid: nearest other lipid (any lab), nearest lipid measured by a DIFFERENT lab, and the number of distinct labs
      with a lipid within Tanimoto >= 0.5/0.6/0.7/0.8 (including itself), over all data / vitro-only / vivo-only.
Lab-sets per lipid come from the rows where the lipid was measured (column `lab`).
Output: outputs/cache/i02_nn.csv.gz"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from rdkit.ML.Cluster import Butina
import i_common as C
RDLogger.DisableLog("rdApp.*")

d = C.all_rows()
SM = sorted(set(d.IL_SMILES))
N = len(SM)
labs = sorted(set(d.lab)); lab_i = {l: i for i, l in enumerate(labs)}
def masks(x):
    g = x.groupby("IL_SMILES").lab.agg(lambda s: sum(1 << lab_i[l] for l in set(s)))
    return np.array([int(g.get(s, 0)) for s in SM], dtype=np.int64)
M_ALL, M_VITRO, M_VIVO = masks(d), masks(d[d.arm == "vitro"]), masks(d[d.arm == "vivo"])
gen = G.GetMorganGenerator(radius=2, fpSize=2048)
FPS = [gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in SM]
THR = (0.5, 0.6, 0.7, 0.8)
pop = np.vectorize(lambda v: bin(int(v)).count("1"))


def work(i):
    sim = np.array(DataStructs.BulkTanimotoSimilarity(FPS[i], FPS), dtype=np.float32)
    s2 = sim.copy(); s2[i] = -1
    j_any = int(np.argmax(s2))
    cross = (M_ALL & ~M_ALL[i]) != 0
    c2 = np.where(cross, s2, -1); j_c = int(np.argmax(c2))
    out = dict(i=i, nn_any=float(s2[j_any]), nn_any_j=j_any, nn_cross=float(c2[j_c]) if c2[j_c] >= 0 else np.nan, nn_cross_j=j_c)
    for t in THR:
        sel = sim >= t - 1e-6
        for nm, M in (("all", M_ALL), ("vitro", M_VITRO), ("vivo", M_VIVO)):
            m = int(np.bitwise_or.reduce(M[sel])) if sel.any() else 0
            out[f"nlab_{nm}_{int(t*100)}"] = bin(m).count("1")
    jj = np.flatnonzero(sim[i + 1:] >= 0.6 - 1e-6) + i + 1
    j7 = jj[sim[jj] >= 0.7 - 1e-6]
    return out, jj.astype(np.int32), j7.astype(np.int32)


def butina(nbr, n):
    order = sorted(range(n), key=lambda i: (-len(nbr[i]), -i))
    cl = -np.ones(n, int); k = 0
    for i in order:
        if cl[i] >= 0: continue
        cl[i] = k
        for j in nbr[i]:
            if cl[j] < 0: cl[j] = k
        k += 1
    return cl


def nbrs(pairs, n):
    nb = [[] for _ in range(n)]
    for i, js in enumerate(pairs):
        for j in js:
            nb[i].append(int(j)); nb[int(j)].append(i)
    return nb


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("P3_NPROC", "6"))) as p:
        res = p.map(work, range(N), chunksize=40)
    print("pass done", round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame([r[0] for r in res]).sort_values("i")
    df.insert(0, "IL_SMILES", [SM[i] for i in df.i])
    df["labs_self"] = pop(M_ALL); df["labs_self_vitro"] = pop(M_VITRO); df["labs_self_vivo"] = pop(M_VIVO)
    vals = {}
    for c, k in ((0.6, 1), (0.7, 2)):
        nb = nbrs([r[k] for r in res], N)
        cl = butina(nb, N); df[f"cl{int(c*10):02d}"] = cl
        sz = pd.Series(cl).map(pd.Series(cl).value_counts()).values
        df[f"clsize{int(c*10):02d}"] = sz
        vals[f"n_clusters_{c}"] = int(cl.max() + 1); vals[f"singletons_{c}"] = int((sz == 1).sum()); vals[f"max_size_{c}"] = int(sz.max())
        # validate against rdkit on a subsample
        rng = np.random.default_rng(0); sub = sorted(rng.choice(N, 1500, replace=False))
        dist = []
        for a in range(len(sub)):
            for b in range(a):
                dist.append(1 - DataStructs.TanimotoSimilarity(FPS[sub[a]], FPS[sub[b]]))
        ref = Butina.ClusterData(dist, len(sub), 1 - c + 1e-6, isDistData=True)
        sn = [[] for _ in sub]
        for a in range(len(sub)):
            for b in range(a):
                if dist[a * (a - 1) // 2 + b] <= 1 - c + 1e-6: sn[a].append(b); sn[b].append(a)
        mine = butina(sn, len(sub))
        ref_lab = -np.ones(len(sub), int)
        for k_, cl_ in enumerate(ref):
            for m_ in cl_: ref_lab[m_] = k_
        # compare partitions exactly
        same = all(len(set(ref_lab[mine == k_])) == 1 for k_ in set(mine)) and len(set(mine)) == len(set(ref_lab))
        vals[f"rdkit_identical_partition_{c}"] = bool(same)
        print("cut", c, vals[f"n_clusters_{c}"], "clusters", vals[f"singletons_{c}"], "singletons, max", vals[f"max_size_{c}"], "rdkit identical:", same, flush=True)
    df.drop(columns=["i"]).to_csv(os.path.join(C.R, "i02_nn.csv.gz"), index=False, compression="gzip", float_format="%.4f")
    vals.update(n_lipids=N, n_labs=len(labs), labs=labs, seconds=round(time.time() - t0))
    json.dump(vals, open(os.path.join(C.R, "i02_butina_validation.json"), "w"), indent=1)
