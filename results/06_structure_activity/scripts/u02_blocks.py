"""U02: block-level within-series estimates for every feature x series definition x variant, plus uncentred pooled and between-series.
Variants: all | nocav | clean | chem  (rows filtered before per-lipid means; series labels fixed from the full lipid set) ; each also 'size' (partial on
Heavy.Atoms series-centred).  Output outputs/cache/u02_blocks.csv.gz (block-level rows) ."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import u_common as U

SIZE_SELF = {"Heavy.Atoms", "heavy", "R_n_heavy"}


def job(a):
    arm, variant, bk, lab, Xv, cols, y, series, h = a
    out = []
    ok = np.isfinite(y)
    yr = stats.rankdata(y)
    CODES = {dn: pd.Categorical(pd.Series(ser)).codes.astype(int) for dn, ser in series.items()}
    for j, f in enumerate(cols):
        x = Xv[:, j]
        m = np.isfinite(x)
        if m.sum() >= 15 and len(np.unique(x[m])) >= 3:
            r = stats.spearmanr(x[m], y[m])[0]
            if np.isfinite(r):
                out.append(dict(arm=arm, variant=variant, defn="pooled", adj="none", feature=f, block=bk, lab=lab, rho=float(r), n=int(m.sum()), n_series=1))
        for dn, ser in series.items():
            codes = CODES[dn]
            for adj in ("none", "size"):
                if adj == "size" and f in SIZE_SELF: continue
                r = U.block_within(x, y, ser, h if adj == "size" else None, codes=codes)
                if r is None: continue
                r.update(arm=arm, variant=variant, defn=dn, adj=adj, feature=f, block=bk, lab=lab); out.append(r)
            if True:
                b = U.block_between(x, y, ser)
                if b: out.append(dict(arm=arm, variant=variant, defn=dn, adj="between", feature=f, block=bk, lab=lab, rho=b["rho"], n=b["n"], n_series=b["n"]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    M, grp = U.feature_matrix()
    pd.Series(grp).rename("group").to_csv(os.path.join(U.R, "u02_feature_groups.csv"))
    cols = list(M.columns)
    L = pd.read_csv(os.path.join(U.R, "u01_series_labels.csv.gz")).set_index(["block", "IL_SMILES"])
    jobs = []
    for arm in ("vitro", "vivo"):
        for variant in ("all", "nocav", "clean", "chem"):
            t = U.lipid_block_table(arm, variant)
            for bk, g in t.groupby("block", sort=False):
                lab = g.lab.iloc[0]
                idx = pd.MultiIndex.from_arrays([g.block, g.IL_SMILES])
                lb = L.reindex(idx)
                series = {dn: lb[dn].values for dn in U.SERIES_DEFS}
                Xv = M.reindex(g.IL_SMILES.values).values.astype(float)
                h = M["Heavy.Atoms"].reindex(g.IL_SMILES.values).values.astype(float)
                jobs.append((arm, variant, bk, lab, Xv, cols, g.value.values.astype(float), series, h))
    print(len(jobs), "jobs", cols.__len__(), "features", flush=True)
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = p.map(job, jobs, chunksize=1)
    R = pd.DataFrame([r for rr in res for r in rr])
    R.to_csv(os.path.join(U.R, "u02_blocks.csv.gz"), index=False, compression="gzip")
    print(R.groupby(["arm", "variant", "defn", "adj"]).size().to_string()); print("done", round(time.time() - t0), "s")
