"""Q04: aggregation of head-swap pairs. unit chain: pair -> scaffold (exp, core_key, classpair; mean over blocks/recipes)
-> lab (EB-variance, DL random effects across labs, HKSJ CI).  Provides cohort filters and the pair-class RE table."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import q_common as q, p3lib

R = p3lib.OUT
COHORTS = ["all", "clean", "nocaveat", "chem", "noassumed"]


def load_pairs(arm):
    d = pd.read_csv(os.path.join(R, f"q03_pairs_{arm}.csv.gz"), keep_default_na=False, na_values=[""])
    d["cargo"] = d.cargo.fillna("")
    return d


def cohort(d, name):
    if name == "all": return d
    if name == "clean": return d[d.clean]
    if name == "nocaveat": return d[~d.caveat]
    if name == "chem": return d[d.chem >= 0.999]
    if name == "noassumed": return d[d.assumed <= 0.0]
    raise ValueError(name)


def scaffold_obs(d, kind="term", ladder_only=True, key_extra=()):
    """one observation per (lab, exp, classpair, core): mean delta over blocks/recipes/head variants"""
    d = d[(d.kind == kind) & (d.cls_lo != d.cls_hi)]
    keys = ["lab", "exp", "cls_lo", "cls_hi", "core_key"] + list(key_extra)
    g = d.groupby(keys, sort=False)
    o = g.agg(delta=("delta", "mean"), n_pairs=("delta", "size"), n_blocks=("eblock", "nunique"),
              attach=("attach_lo", "first"), name=("name_lo", "first")).reset_index()
    return o


def pooled_sigma2(o, min_n=3):
    """within lab x classpair scaffold-delta variance, pooled by df (used as EB prior)"""
    num = den = 0.0
    for _, g in o.groupby(["lab", "cls_lo", "cls_hi"]):
        if len(g) >= min_n:
            num += g.delta.var(ddof=1) * (len(g) - 1); den += len(g) - 1
    return (num / den if den else 1.0), den


def lab_obs(o, s2=None, df0=4.0, key_extra=()):
    """lab-level estimate per classpair: mean over scaffolds; EB variance (shrinks empirical variance towards pooled)"""
    if s2 is None:
        s2, _ = pooled_sigma2(o)
    rows = []
    for k, g in o.groupby(["lab", "cls_lo", "cls_hi"] + list(key_extra), sort=False):
        n = len(g)
        emp = g.delta.var(ddof=1) if n > 1 else np.nan
        v = ((df0 * s2 + (n - 1) * (emp if n > 1 else 0.0)) / (df0 + n - 1)) / n
        rows.append(dict(lab=k[0], cls_lo=k[1], cls_hi=k[2], est=g.delta.mean(), var=v, n_sc=n, n_exp=g.exp.nunique(),
                         n_pairs=int(g.n_pairs.sum()), **({} if not key_extra else dict(zip(key_extra, k[3:])))))
    return pd.DataFrame(rows)


def re_pair(lo):
    """RE across labs for each classpair"""
    out = []
    for (a, b), g in lo.groupby(["cls_lo", "cls_hi"]):
        z = g.est.values; v = g["var"].values; k = len(g)
        if k >= 2:
            mu, se_h, lo_, hi_, tau2, I2 = q.hksj(z, v)
        else:
            mu, se_h, lo_, hi_, tau2, I2 = z[0], np.sqrt(v[0]), np.nan, np.nan, 0.0, 0.0
        # leave-one-lab-out range
        loo = [q.dl(np.delete(z, i), np.delete(v, i))[0] for i in range(k)] if k >= 3 else []
        out.append(dict(cls_lo=a, cls_hi=b, n_labs=k, n_exp=int(g.n_exp.sum()), n_sc=int(g.n_sc.sum()), n_pairs=int(g.n_pairs.sum()),
                        est=mu, se=se_h, lo=lo_, hi=hi_, tau2=tau2, I2=I2, labs_pos=int((z > 0).sum()), labs_neg=int((z < 0).sum()),
                        eqlab_mean=float(z.mean()), loo_min=min(loo) if loo else np.nan, loo_max=max(loo) if loo else np.nan,
                        labs=";".join(sorted(g.lab))))
    return pd.DataFrame(out)


if __name__ == "__main__":
    allr = []
    for arm in ("vitro", "vivo"):
        P0 = load_pairs(arm)
        for c in COHORTS:
            d = cohort(P0, c)
            o = scaffold_obs(d)
            if o.empty: continue
            s2, df = pooled_sigma2(o)
            lo = lab_obs(o, s2)
            r = re_pair(lo); r["arm"] = arm; r["cohort"] = c; r["sigma2_pool"] = s2; r["sigma2_df"] = df
            allr.append(r)
            lo.assign(arm=arm, cohort=c).to_csv(os.path.join(R, f"q04_labobs_{arm}_{c}.csv"), index=False)
            print(arm, c, "scaffold obs", len(o), "lab obs", len(lo), "classpairs", len(r), "sigma2_pool %.3f (df %d)" % (s2, df))
    A = pd.concat(allr)
    A.to_csv(os.path.join(R, "q04_classpair_re.csv"), index=False)
    s = A[(A.arm == "vitro") & (A.cohort == "all") & (A.n_labs >= 3)].sort_values("n_sc", ascending=False)
    print(s[["cls_lo", "cls_hi", "n_labs", "n_sc", "est", "lo", "hi", "I2", "labs_pos", "labs_neg", "loo_min", "loo_max"]].round(3).to_string())
