"""Stream R shared helpers: lipid x block tables with OWN architecture features (r01_arch.csv.gz), library keys,
Butina clusters (e00_clusters.csv.gz = count-ECFP4 Butina cl60/cl70, own sparse implementation of the same algorithm),
within-stratum (fixed-effect) partial-rank estimators, lab-level random-effects aggregation, LOLO, lab-split validation.
p3lib/p3feat/p3meta untouched."""
import sys, os, warnings, functools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta
warnings.filterwarnings("ignore")
RES = p3lib.OUT
COHORTS = ["all", "clean", "nocav", "chem"]


@functools.lru_cache(maxsize=None)
def arch():
    return pd.read_csv(os.path.join(RES, "r01_arch.csv.gz"))


@functools.lru_cache(maxsize=None)
def clusters():
    return pd.read_csv(os.path.join(RES, "e00_clusters.csv.gz"))


@functools.lru_cache(maxsize=None)
def libmap():
    m = pd.read_csv(os.path.join(RES, "i01_prefix_map.csv"))
    return m[["arm", "Experiment_ID", "IL_name", "IL_SMILES", "fam_a"]]


def rows(arm, cohort="all"):
    d = p3lib.load(arm)
    d = d[(d.IL_SMILES != "") & d.Experiment_value.notna()].copy()
    mt = d["Model_type"].where(d["Model_type"] != "", "NA")
    if arm == "vivo":
        tgt = d["Model_target"].where(d["Model_target"] != "", "NA")
        rt = d["Route_of_administration"].where(d["Route_of_administration"] != "", "NA")
        d["eblock"] = d.Experiment_ID + "|" + mt + "|" + tgt + "|" + rt
    else:
        d["eblock"] = d.Experiment_ID + "|" + mt
    if cohort == "clean":
        d = d[d.Experiment_ID.isin(p3lib.audited_clean_experiments())]
    elif cohort == "nocav":
        d = d[~d.caveat]
    elif cohort == "chem":
        d = d[d.design_axis == "chemistry"]
    return d


def organ_of(t):
    t = str(t)
    if t.startswith("liver"): return "liver"
    if t.startswith("spleen"): return "spleen"
    if t.startswith("lung"): return "lung"
    return "other"


_cache = {}
def lipid_tab(arm, cohort="all"):
    key = (arm, cohort)
    if key in _cache: return _cache[key]
    d = rows(arm, cohort)
    d = d.merge(libmap(), on=["arm", "Experiment_ID", "IL_name", "IL_SMILES"], how="left")
    d["fam_a"] = d["fam_a"].fillna("U:" + d.Experiment_ID)
    g = d.groupby(["eblock", "IL_SMILES"], sort=False)
    t = g.agg(value=("Experiment_value", "mean"), nrow=("Experiment_value", "size"), lab=("lab", "first"),
              exp=("Experiment_ID", "first"), il_name=("IL_name", "first"), fam=("fam_a", "first"),
              target=("Model_target", "first"), route=("Route_of_administration", "first"),
              HA=("Heavy.Atoms", "first"), caveat=("caveat", "max"), dax=("design_axis", "first")).reset_index()
    t = t.merge(arch(), on="IL_SMILES", how="left").merge(clusters()[["IL_SMILES", "cl60", "cl70"]], on="IL_SMILES", how="left")
    t["Cper"] = t.tail_C_arm / t.n_dom6.clip(lower=1)
    t["cone"] = t.tail_C_arm / t.head_heavy.clip(lower=1)
    t["organ"] = t.target.map(organ_of) if arm == "vivo" else "vitro"
    t["arm"] = arm
    _cache[key] = t
    return t


# ---------------------------------------------------------------- partial / within-stratum estimator
def _demean(v, gid):
    if gid is None: return v - v.mean(axis=0)
    out = v.astype(float).copy()
    df = pd.DataFrame(out.reshape(len(out), -1)); df["g"] = gid
    mu = df.groupby("g").transform("mean").values
    return (df.drop(columns="g").values - mu).reshape(v.shape)


def fe_partial(x, y, gid=None, Z=None, min_n=15, binary=False, minor=5):
    """x, y float arrays (ranks for rho; raw for beta); gid group codes or None; Z (n,k) covariates or None.
    Within-group (demeaned) partial correlation / OLS slope. Returns dict(r, beta, se, n, ng, df) or None.
    Singleton groups carry no within-group information and are dropped. Binary x: need >=minor of each class
    among informative rows."""
    m = np.isfinite(x) & np.isfinite(y)
    if Z is not None: m &= np.all(np.isfinite(Z), axis=1)
    if gid is not None:
        gid = np.asarray(gid)[m]
    x = x[m]; y = y[m]; Zm = None if Z is None else Z[m]
    if gid is not None:
        s = pd.Series(gid); cnt = s.map(s.value_counts()).values
        keep = cnt >= 2
        x, y, gid = x[keep], y[keep], gid[keep]
        if Zm is not None: Zm = Zm[keep]
    n = len(x)
    if n < min_n: return None
    if binary:
        # informative rows: groups with both classes present
        if gid is not None:
            gs = pd.DataFrame({"g": gid, "x": x}).groupby("g").x.transform(lambda a: a.nunique())
            keep = (gs.values >= 2)
            x, y, gid = x[keep], y[keep], gid[keep]
            if Zm is not None: Zm = Zm[keep]
            n = len(x)
        if n < min_n or min((x == 1).sum(), (x == 0).sum()) < minor: return None
    ng = len(np.unique(gid)) if gid is not None else 1
    xd = _demean(x, gid); yd = _demean(y, gid)
    k = 0
    if Zm is not None:
        Zd = _demean(Zm, gid)
        if np.linalg.matrix_rank(Zd) < Zd.shape[1]: return None
        k = Zd.shape[1]
        bx = np.linalg.lstsq(Zd, xd, rcond=None)[0]; by = np.linalg.lstsq(Zd, yd, rcond=None)[0]
        xd = xd - Zd @ bx; yd = yd - Zd @ by
    sxx = (xd ** 2).sum(); syy = (yd ** 2).sum()
    if sxx < 1e-12 or syy < 1e-12: return None
    df_ = n - ng - k - 1
    if df_ < 8: return None
    r = float((xd * yd).sum() / np.sqrt(sxx * syy))
    b = float((xd * yd).sum() / sxx)
    res = yd - b * xd
    se = float(np.sqrt((res ** 2).sum() / df_ / sxx))
    return dict(r=r, beta=b, se=se, n=n, ng=ng, df=df_)


def rk(a):
    a = np.asarray(a, float)
    out = np.full(len(a), np.nan); m = np.isfinite(a)
    out[m] = stats.rankdata(a[m]); return out


def codes(s):
    return pd.factorize(pd.Series(s).astype(str))[0]


def block_estimates(t, xcol, binary=False, adj=(), strat=None, scope=None, min_n=15, minor=5, xfun=None):
    """One estimate per block. adj: list of column names (rank-transformed within block) to partial out.
    strat: None | 'fam' | 'cl60' | 'cl70' (group fixed effects). xfun: callable(block_df)->x array."""
    out = []
    for bk, g in t.groupby("eblock", sort=False):
        if scope is not None:
            g = g[scope(g)]
            if len(g) == 0: continue
        x = np.asarray(xfun(g) if xfun is not None else g[xcol].values, float)
        y = g.value.values.astype(float)
        gid = None if strat is None else codes(g[strat])
        Z = None
        if adj:
            Z = np.column_stack([rk(g[a].values) for a in adj])
        xr = x if binary else rk(x)
        r1 = fe_partial(xr, rk(y), gid, Z, min_n, binary, minor)
        if r1 is None: continue
        # raw-scale beta (units of x per z of value) with the same design
        Zr = None if not adj else np.column_stack([g[a].values.astype(float) for a in adj])
        r2 = fe_partial(x, y, gid, Zr, min_n, binary, minor)
        out.append(dict(block=bk, lab=g.lab.iloc[0], rho=r1["r"], n=r1["df"] + 3, nn=r1["n"], ng=r1["ng"],
                        beta=(r2["beta"] if r2 else np.nan), se=(r2["se"] if r2 else np.nan)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- aggregation
def lab_table(b, scale="rho"):
    b = b.copy()
    if scale == "rho":
        b = b.dropna(subset=["rho"]); b["e"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    else:
        b = b.dropna(subset=["beta", "se"]); b = b[b.se > 0]; b["e"] = b.beta; b["w"] = 1 / b.se ** 2
    if len(b) == 0: return pd.DataFrame(columns=["lab", "z", "v", "nb", "n"])
    g = b.groupby("lab").apply(lambda q: pd.Series(dict(z=np.average(q.e, weights=q.w), v=1 / q.w.sum(), nb=len(q), n=q.nn.sum() if "nn" in q else q.n.sum())), include_groups=False)
    return g.reset_index()


def re_hk(z, v):
    z = np.asarray(z, float); v = np.asarray(v, float); K = len(z)
    if K < 2: return dict(mu=float(z[0]) if K else np.nan, lo=np.nan, hi=np.nan, p=np.nan, I2=np.nan, tau2=np.nan)
    mu, se, tau2, I2 = p3meta.re_meta(z, v)
    w = 1 / (v + tau2); q = np.sum(w * (z - mu) ** 2) / (K - 1)
    se_hk = np.sqrt(max(1.0, q) / np.sum(w)); t = stats.t.ppf(0.975, K - 1)
    p = 2 * stats.t.sf(abs(mu / se_hk), K - 1) if se_hk > 0 else np.nan
    return dict(mu=float(mu), lo=float(mu - t * se_hk), hi=float(mu + t * se_hk), p=float(p), I2=float(I2), tau2=float(tau2))


def summarize(b, scale="rho", loo=True, min_labs=3):
    """b: block-estimate DataFrame. Returns dict: pooled (rho or beta), CI, p (HKSJ), K labs, blocks, n lipids,
    I2, labs +/-, LOLO min/max."""
    if b is None or len(b) == 0: return dict(K=0)
    L = lab_table(b, scale)
    K = len(L)
    if K == 0: return dict(K=0)
    r = re_hk(L.z.values, L.v.values)
    f = (lambda u: float(np.tanh(u))) if scale == "rho" else (lambda u: float(u))
    out = dict(K=K, n_blocks=int(L.nb.sum()), n_lipids=int(L.n.sum()), est=f(r["mu"]), lo=f(r["lo"]) if np.isfinite(r["lo"]) else np.nan,
               hi=f(r["hi"]) if np.isfinite(r["hi"]) else np.nan, p=r["p"], I2=r["I2"], labs_pos=int((L.z > 0).sum()), labs_neg=int((L.z < 0).sum()),
               lolo_min=np.nan, lolo_max=np.nan, worst_lab=None)
    if loo and K >= min_labs + 1:
        vals = []
        for i in range(K):
            m = np.ones(K, bool); m[i] = False
            vals.append((f(re_hk(L.z.values[m], L.v.values[m])["mu"]), L.lab.iloc[i]))
        out["lolo_min"] = min(v for v, _ in vals); out["lolo_max"] = max(v for v, _ in vals)
        out["lolo_sign_stable"] = bool(np.sign(out["lolo_min"]) == np.sign(out["lolo_max"]) and out["lolo_min"] != 0)
    out["labs"] = ",".join(sorted(L.lab))
    return out


def fmt(s, nd=3):
    if not s or s.get("K", 0) == 0: return "n/a"
    return (f"{s['est']:+.{nd}f} [{s['lo']:+.{nd}f},{s['hi']:+.{nd}f}] K={s['K']} blk={s['n_blocks']} "
            f"{s['labs_pos']}+/{s['labs_neg']}- I2={s['I2']:.2f} p={s['p']:.3f} LOLO[{s['lolo_min']:+.{nd}f},{s['lolo_max']:+.{nd}f}]")
