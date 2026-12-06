"""Stream U common: block/lipid tables, series labels, feature matrix, within-series estimators, lab aggregation.
Own module. Reads p3lib (rows), outputs/cache/mol_features.csv.gz, r01_arch.csv.gz (stream R n_dom6 etc.), h02_mol_basicity.csv.gz (stream H),
outputs/cache/i01_prefix_map.csv (stream I library prefix), outputs/cache/q02_slots.csv.gz (stream Q head slots).
Does NOT import p3meta.aggregate (own DL/HKSJ below, cross-checked against p3meta.re_meta in u02 selftest)."""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib
warnings.filterwarnings("ignore")
R = p3lib.OUT
MIN_BLOCK = 15      # lipids in a block (as streams B/I)
MIN_SERIES = 5      # lipids per series within a block (task spec)
MIN_KEPT = 10       # lipids in kept (>=5, varying) series for a block-feature estimate
SERIES_DEFS = ["prefix", "bu60", "bu70", "headcore", "tailcore"]


def rows(arm):
    d = p3lib.load(arm).copy()
    if arm == "vivo":
        d["block"] = d["block"] + "|" + d["Model_type"].where(d["Model_type"] != "", "NA")
    return d[d.IL_SMILES != ""].copy()


def lipid_block_table(arm, variant="all"):
    """one row per (block, IL_SMILES): mean Experiment_value over the variant's rows, lab, exp, IL_name."""
    d = rows(arm)
    if variant == "nocav":
        d = d[~d.caveat]
    elif variant == "chem":
        d = d[d.design_axis == "chemistry"]
    elif variant == "clean":
        d = d[d.Experiment_ID.isin(set(p3lib.audited_clean_experiments()))]
    d = d[np.isfinite(d.Experiment_value)]
    g = d.groupby(["block", "IL_SMILES"], sort=False)
    t = g.agg(value=("Experiment_value", "mean"), nrow=("Experiment_value", "size"), lab=("lab", "first"),
              exp=("Experiment_ID", "first"), IL_name=("IL_name", "first")).reset_index()
    t["arm"] = arm
    n = t.groupby("block").value.transform("size")
    return t[n >= MIN_BLOCK].reset_index(drop=True)


def feature_matrix():
    """lipid x feature table: mol_features (59 p3feat) + stored descriptors + stream R (real tails) + stream H basicity.
    Returns (df indexed by IL_SMILES, dict feature->group)."""
    ft = pd.read_csv(os.path.join(R, "mol_features.csv.gz")).drop_duplicates("IL_SMILES").set_index("IL_SMILES")
    grp = {c: "p3feat" for c in ft.columns}
    # stored descriptors (first row per SMILES)
    d = pd.concat([p3lib.load("vitro"), p3lib.load("vivo")], ignore_index=True)
    d = d[d.IL_SMILES != ""].drop_duplicates("IL_SMILES").set_index("IL_SMILES")
    st = ["Rings", "Aromatic.Rings", "Rotatable.Bonds", "ExactMolWt", "Topological.Polar.Surface.Area", "Hydrogen.Bond.Donors",
          "Hydrogen.Bond.Acceptors", "LogP", "Molar.Refractivity", "Fraction.sp3.Carbons", "sp3.Carbons", "Nitrogen.Count",
          "Heavy.Atoms", "has_carbonate", "has_disulfide"]
    sd = d[st].reindex(ft.index)
    for c in st:
        grp[c] = "stored"
    r = pd.read_csv(os.path.join(R, "r01_arch.csv.gz")).drop_duplicates("IL_SMILES").set_index("IL_SMILES")
    rc = ["n_dom6", "n_arms", "tail_C", "tail_C_noCO", "dom_len_mean", "dom_len_max", "dom_len_min", "dom_asym", "n_short_alkyl",
          "spacer_C", "n_dbl", "n_branched_dom", "n_branch_beta", "n_ester_link", "att_ester_acyl", "att_ester_alkoxy", "att_amide_acyl",
          "att_N_alkyl_amine", "dN_link_mean", "n_arm_OH", "n_ring_tail"]
    rd = r[rc].reindex(ft.index).add_prefix("R_")
    for c in rd.columns:
        grp[c] = "R_realtails"
    h = pd.read_csv(os.path.join(R, "h02_mol_basicity.csv.gz")).drop_duplicates("IL_SMILES").set_index("IL_SMILES")
    hc = ["pk1", "pk2", "pk_min", "pk_mean", "ens_Z7.4", "ens_pH50", "n_sites_pk_gt7.4", "n_sites_pk_lt6.5", "pk_range",
          "top_ester_le3", "top_OH_le3", "h5_basicity_molecular_consensus"]
    hd = h[hc].reindex(ft.index).add_prefix("H_")
    for c in hd.columns:
        grp[c] = "H_basicity"
    M = pd.concat([ft, sd, rd, hd], axis=1)
    M = M.apply(pd.to_numeric, errors="coerce")
    return M, {c: grp[c] for c in M.columns}


# ------------------------------------------------------------------ estimators
def _rank_in_block(a):
    return stats.rankdata(a)


def block_within(x, y, ser, h=None, min_series=MIN_SERIES, min_kept=MIN_KEPT, codes=None):
    """x feature, y value (z), ser series label (None/NaN = unassigned), h optional size covariate (Heavy.Atoms).
    Series kept: >= min_series lipids with finite x and sd(x)>0 (after dropping NaN).  Within-series estimates:
      rho  : Pearson of series-centred ranks (ranks of x and y taken over the whole block) = rank analogue of an FE regression
      beta : OLS slope of series-centred y on series-centred x (z per unit feature), cluster-robust (CR1) over series
      tot  : Spearman(x,y) over the SAME kept lipids, uncentred (like-for-like pooled);  also returns n, n_series
      if h given: rho/beta partialled on series-centred rank(h) / h.  (numpy implementation; `codes` = integer series codes, -1 = none)"""
    if codes is None:
        cat = pd.Categorical(pd.Series(ser)); codes = cat.codes.astype(int)
    m = np.isfinite(x) & np.isfinite(y) & (codes >= 0)
    if h is not None:
        m &= np.isfinite(h)
    if m.sum() < min_kept:
        return None
    x = x[m]; y = y[m]; c = codes[m]
    ncod = c.max() + 1
    cnt = np.bincount(c, minlength=ncod).astype(float)
    mx = np.bincount(c, weights=x, minlength=ncod) / np.maximum(cnt, 1)
    vx = np.bincount(c, weights=(x - mx[c]) ** 2, minlength=ncod) / np.maximum(cnt, 1)
    good = (cnt >= min_series) & (vx > 1e-18)
    kp = good[c]
    if kp.sum() < min_kept:
        return None
    xr = stats.rankdata(x)[kp]; yr = stats.rankdata(y)[kp]
    xk = x[kp]; yk = y[kp]; ck = c[kp]
    uc, ci = np.unique(ck, return_inverse=True); ns = len(uc); n = len(xk)
    cn = np.bincount(ci, minlength=ns).astype(float)
    def cen(v):
        return v - (np.bincount(ci, weights=v, minlength=ns) / cn)[ci]
    xc, yc, xrc, yrc = cen(xk), cen(yk), cen(xr), cen(yr)
    if h is not None:
        hh = h[m][kp]; hc = cen(hh); hrc = cen(stats.rankdata(h[m])[kp])
        if np.var(hc) <= 1e-12 or np.var(hrc) <= 1e-12: return None
        def res(a, b):
            return a - (np.dot(a, b) / np.dot(b, b)) * b
        xc, yc = res(xc, hc), res(yc, hc); xrc, yrc = res(xrc, hrc), res(yrc, hrc)
    if np.var(xrc) <= 1e-12 or np.var(yrc) <= 1e-12:
        return None
    rho = float(np.corrcoef(xrc, yrc)[0, 1])
    sxx = float(np.dot(xc, xc))
    if sxx <= 1e-12:
        return None
    beta = float(np.dot(xc, yc) / sxx)
    e = yc - beta * xc
    sc = np.bincount(ci, weights=xc * e, minlength=ns)
    G = ns
    if G >= 3:
        v = (np.sum(sc ** 2) / sxx ** 2) * (G / (G - 1)) * ((n - 1) / max(n - ns - 1, 1))
    else:
        v = (np.sum(e ** 2) / max(n - ns - 1, 1)) / sxx
    tot = float(stats.spearmanr(xk, yk)[0])
    mxs = np.full(ns, -np.inf); mns = np.full(ns, np.inf)
    np.maximum.at(mxs, ci, xk); np.minimum.at(mns, ci, xk)
    return dict(rho=rho, beta=beta, se_beta=float(np.sqrt(max(v, 1e-12))), n=n, n_series=ns, tot=tot,
                sd_x_w=float(np.sqrt(sxx / n)), sd_x_tot=float(np.std(xk)), range_x_w=float(np.mean(mxs - mns)))


def block_between(x, y, ser, min_series=MIN_SERIES, min_groups=8):
    m = np.isfinite(x) & np.isfinite(y) & pd.notna(ser)
    df = pd.DataFrame(dict(x=x[m], y=y[m], s=np.asarray(ser)[m]))
    sz = df.groupby("s").x.transform("size"); df = df[sz >= min_series]
    gm = df.groupby("s").agg(x=("x", "mean"), y=("y", "mean"))
    if len(gm) < min_groups or gm.x.nunique() < 3:
        return None
    r = stats.spearmanr(gm.x, gm.y)[0]
    return None if not np.isfinite(r) else dict(rho=float(r), n=len(gm))


# ------------------------------------------------------------------ aggregation
def dl(z, v):
    z = np.asarray(z, float); v = np.asarray(v, float); w = 1 / v
    mu_f = np.sum(w * z) / np.sum(w); Q = np.sum(w * (z - mu_f) ** 2); k = len(z)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (v + tau2); mu = np.sum(ws * z) / np.sum(ws); se = np.sqrt(1 / np.sum(ws))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 and k > 1 else 0.0
    return mu, se, tau2, I2, ws, Q


def lab_level(bl, kind):
    """bl: block-level DataFrame [lab, block, rho|beta, n, se_beta]. kind 'rho': (n-ns-3)-weighted Fisher z by lab, var=1/w.
    kind 'beta': inverse-variance fixed effect of block betas within lab (var=1/sum w).  Returns DataFrame lab, z, v, nb."""
    out = []
    for lab, g in bl.groupby("lab"):
        if kind == "rho":
            z = np.arctanh(np.clip(g.rho.values, -0.999, 0.999)); w = np.maximum(g.n.values - g.n_series.values - 3, 1).astype(float)
            zl = np.average(z, weights=w); out.append((lab, zl, 1.0 / w.sum(), len(g)))
        else:
            w = 1 / np.maximum(g.se_beta.values, 1e-6) ** 2
            out.append((lab, np.average(g.beta.values, weights=w), 1.0 / w.sum(), len(g)))
    return pd.DataFrame(out, columns=["lab", "z", "v", "nb"])


def pool(ll, kind="rho"):
    """DL RE across labs with HKSJ CI.  Returns dict (rho or beta scale) or None if <2 labs."""
    k = len(ll)
    if k < 2:
        return None
    mu, se, tau2, I2, ws, Q = dl(ll.z.values, ll.v.values)
    # HKSJ
    q = np.sum(ws * (ll.z.values - mu) ** 2) / (k - 1)
    se_h = np.sqrt(max(q, 1.0) / np.sum(ws)) if True else se
    t = stats.t.ppf(0.975, k - 1)
    p = 2 * stats.t.sf(abs(mu / se_h), k - 1) if se_h > 0 else np.nan
    f = (lambda a: float(np.tanh(a))) if kind == "rho" else float
    pos = int((ll.z > 0).sum()); neg = int((ll.z < 0).sum())
    return dict(est=f(mu), lo=f(mu - t * se_h), hi=f(mu + t * se_h), se=float(se_h), p=float(p), I2=float(I2), n_labs=k,
                labs_pos=pos, labs_neg=neg, zmu=float(mu))


def bh(p):
    p = np.asarray(p, float); ok = np.isfinite(p); q = np.full(len(p), np.nan)
    pp = p[ok]; n = len(pp)
    if n == 0: return q
    o = np.argsort(pp); qq = np.minimum.accumulate((pp[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    r = np.empty(n); r[o] = np.clip(qq, 0, 1); q[ok] = r
    return q
