"""Block-level estimators and lab-level random-effects aggregation (the ONE implementation).
Aggregation unit = lab (each lab once). Within a lab, block estimates are combined by n-weighted
mean of Fisher z (a lab with 10 blocks must not outvote a lab with 1).
"""
import numpy as np, pandas as pd
from scipy import stats

def feat_table():
    import p3lib, os
    return pd.read_csv(os.path.join(p3lib.OUT, "mol_features.csv.gz"))

def stored_cols():
    return ["Heavy.Atoms","Rings","Aromatic.Rings","Rotatable.Bonds","ExactMolWt","Topological.Polar.Surface.Area",
            "Hydrogen.Bond.Donors","Hydrogen.Bond.Acceptors","LogP","Molar.Refractivity","Fraction.sp3.Carbons",
            "sp3.Carbons","Nitrogen.Count","has_ester","has_carbonate","has_disulfide","Num_carbon_in_tail",
            "num_protonatable_nitrogens","num_permanent_cationic_N","formal_net_charge","num_unsaturated_cc_bonds"]

def lipid_table(d, value="Experiment_value", feats=None, extra=()):
    """One row per (block, lipid): mean value, n rows, lab, exp, + molecule features."""
    ft = feat_table()
    g = d[d.IL_SMILES != ""].groupby(["block", "IL_SMILES"], sort=False)
    t = g.agg(value=(value, "mean"), nrow=(value, "size"), lab=("lab", "first"), exp=("Experiment_ID", "first"),
              **{c: (c, "first") for c in stored_cols() + list(extra) if c in d.columns}).reset_index()
    t = t.merge(ft, on="IL_SMILES", how="left", suffixes=("", "_f"))
    return t

def rho_block(x, y, min_n=15, min_levels=3):
    m = np.isfinite(x) & np.isfinite(y); x = x[m]; y = y[m]
    if len(x) < min_n or len(np.unique(x)) < min_levels: return None
    r = stats.spearmanr(x, y)[0]
    return None if not np.isfinite(r) else (r, len(x))

def partial_rank(x, y, z):
    """Spearman partial correlation of x,y given z (rank residuals)."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z); x, y, z = x[m], y[m], z[m]
    if len(x) < 15 or len(np.unique(x)) < 3 or len(np.unique(z)) < 3: return None
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    def res(a, b):
        sl = np.polyfit(b, a, 1); return a - np.polyval(sl, b)
    r = np.corrcoef(res(rx, rz), res(ry, rz))[0, 1]
    return None if not np.isfinite(r) else (r, len(x))

def re_meta(z, v):
    """DerSimonian-Laird. z effect, v variance. Returns mu, se, tau2, I2."""
    z = np.asarray(z, float); v = np.asarray(v, float); w = 1 / v
    mu_f = np.sum(w * z) / np.sum(w); Q = np.sum(w * (z - mu_f) ** 2); k = len(z)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (v + tau2); mu = np.sum(ws * z) / np.sum(ws); se = np.sqrt(1 / np.sum(ws))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 and k > 1 else 0.0
    return mu, se, tau2, I2

def aggregate(blocks):
    """blocks: DataFrame[lab, block, rho, n]. Returns dict: lab-level RE meta of Fisher z."""
    b = blocks.dropna(subset=["rho"]).copy()
    if b.empty: return None
    b["z"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    lab = b.groupby("lab").apply(lambda g: pd.Series(dict(z=np.average(g.z, weights=g.w), w=g.w.sum(), nb=len(g))), include_groups=False)
    k = len(lab)
    mu, se, tau2, I2 = re_meta(lab.z.values, 1 / lab.w.values) if k > 1 else (lab.z.iloc[0], np.nan, 0, 0)
    # unweighted-by-n sign test over labs
    pos = int((lab.z > 0).sum()); neg = int((lab.z < 0).sum())
    pbin = stats.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg > 0 else np.nan
    zstat = mu / se if se and np.isfinite(se) else np.nan
    return dict(n_blocks=len(b), n_labs=k, n_exps=b.block.str.split("|").str[0].nunique(),
                rho_pooled=float(np.tanh(mu)), se_z=float(se) if np.isfinite(se) else np.nan, tau2=float(tau2), I2=float(I2),
                labs_pos=pos, labs_neg=neg, p_sign=float(pbin), p_re=float(2 * stats.norm.sf(abs(zstat))) if np.isfinite(zstat) else np.nan,
                blocks_pos=int((b.rho > 0).sum()), blocks_neg=int((b.rho < 0).sum()),
                median_block_rho=float(b.rho.median()), n_lipids=int(b.n.sum()))

def screen(lt, feats, ctrl=None, min_n=15):
    rows = []
    for f in feats:
        bl = []
        for bk, g in lt.groupby("block"):
            r = (partial_rank(g[f].values.astype(float), g.value.values, g[ctrl].values.astype(float)) if ctrl
                 else rho_block(g[f].values.astype(float), g.value.values, min_n))
            if r: bl.append(dict(block=bk, lab=g.lab.iloc[0], rho=r[0], n=r[1]))
        a = aggregate(pd.DataFrame(bl)) if bl else None
        if a: a["feature"] = f; rows.append(a)
    return pd.DataFrame(rows)

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)
