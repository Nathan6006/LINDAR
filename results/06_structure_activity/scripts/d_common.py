"""Stream D shared helpers (formulation rules). Not a Part-3 core lib; imports p3lib/p3meta."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3lib, p3meta
from scipy import stats

LEVERS_CAT = ["HL_name", "PEG_name", "CHL_name", "fifthcomponent_name", "Aqueous_buffer", "Mixing_method",
              "Cargo", "Cargo_type", "Dialysis_buffer"]
LEVERS_NUM = ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio",
              "IL_to_nucleicacid_massratio", "IL_to_nucleicacid_chargeratio", "Dose_ug_nucleicacid",
              "aqueous_organic_ratio"]
LEVERS = LEVERS_CAT + LEVERS_NUM

def prep(which):
    d = p3lib.load(which).copy()
    for c in ("Dialysis_buffer",):
        pass
    d["lipid"] = d.IL_SMILES.where(d.IL_SMILES != "", d.IL_name)
    for c in LEVERS_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # normalise missing categorical to NA token
    for c in LEVERS_CAT:
        d[c] = d[c].replace({"": "NA"})
    # round numerics so float noise does not create fake levels
    for c in LEVERS_NUM:
        d[c] = d[c].round(4)
    return d

def clean_set(which):
    ac = set(p3lib.audited_clean_experiments())
    return ac


# ---------------------------------------------------------------- engine ----------------
def demean(a, lip):
    """within-group demean of columns of a (n x p ndarray or 1-d) by integer codes lip"""
    a = np.asarray(a, float)
    one = a.ndim == 1
    if one: a = a[:, None]
    out = a.copy()
    for k in np.unique(lip):
        m = lip == k
        out[m] -= a[m].mean(axis=0)
    return out[:, 0] if one else out

def indep_cols(X, names, tol=1e-7):
    """sequential Gram-Schmidt in given order; return kept idx, dropped names (collinear with earlier cols)"""
    keep = []; Q = []
    for j in range(X.shape[1]):
        v = X[:, j].astype(float).copy(); n0 = np.linalg.norm(v)
        if n0 < 1e-10: continue
        for q in Q: v -= q * (q @ v)
        if np.linalg.norm(v) / n0 > 1e-3:
            Q.append(v / np.linalg.norm(v)); keep.append(j)
    return keep, [names[j] for j in range(X.shape[1]) if j not in keep]

def fe_ols(y, X, lip, names):
    """OLS with lipid fixed effects (via within transform) and HC3 covariance. Returns beta, V, df, n, kept, dropped, vif"""
    y = np.asarray(y, float); n = len(y)
    L = len(np.unique(lip))
    yd = demean(y, lip); Xd = demean(X, lip)
    keep, dropped = indep_cols(Xd, names)
    if not keep: return None
    Xd = Xd[:, keep]; nm = [names[j] for j in keep]
    p = Xd.shape[1]; df = n - L - p
    if df < 3: return None
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    beta = XtXi @ Xd.T @ yd
    e = yd - Xd @ beta
    cnt = pd.Series(lip).map(pd.Series(lip).value_counts()).values
    h = np.einsum("ij,jk,ik->i", Xd, XtXi, Xd) + 1.0 / cnt
    h = np.clip(h, 0, 0.999)
    meat = (Xd * (e / (1 - h))[:, None]).T @ (Xd * (e / (1 - h))[:, None])
    V = XtXi @ meat @ XtXi
    vif = {}
    for j in range(p):
        if p == 1: vif[nm[j]] = 1.0; continue
        o = [k for k in range(p) if k != j]
        b = np.linalg.lstsq(Xd[:, o], Xd[:, j], rcond=None)[0]
        r2 = 1 - np.sum((Xd[:, j] - Xd[:, o] @ b) ** 2) / np.sum(Xd[:, j] ** 2)
        vif[nm[j]] = 1 / max(1 - r2, 1e-9)
    return dict(beta=dict(zip(nm, beta)), V=pd.DataFrame(V, index=nm, columns=nm), df=df, n=n, L=L, dropped=dropped, vif=vif, resid=e, Xd=Xd, nm=nm, yd=yd)

def contrast(fit, pos, neg=None):
    """linear contrast beta[pos]-beta[neg]; neg None means beta[pos]; returns b,se or None"""
    nm = fit["nm"]
    c = pd.Series(0.0, index=nm)
    for p_ in ([pos] if isinstance(pos, str) else pos):
        if p_ not in nm: return None
        c[p_] += 1
    if neg is not None:
        for q_ in ([neg] if isinstance(neg, str) else neg):
            if q_ not in nm: return None
            c[q_] -= 1
    b = float(sum(c[k] * fit["beta"][k] for k in nm)); v = float(c.values @ fit["V"].values @ c.values)
    return b, float(np.sqrt(max(v, 0)))

def lab_meta(est, key="lab", min_labs=2):
    """est: DataFrame[lab, exp, block, b, se]. exp-level: mean b over blocks, se = mean se (blocks of one experiment share formulations: perfectly correlated, conservative).
    lab-level: inverse-variance FE over experiments. Across labs: DerSimonian-Laird RE; HKSJ t-based p. Returns dict."""
    e = est.dropna(subset=["b", "se"]).copy()
    e = e[e.se > 0]
    if e.empty: return None
    ex = e.groupby(["lab", "exp"]).agg(b=("b", "mean"), se=("se", "mean"), nb=("b", "size")).reset_index()
    ex["w"] = 1 / ex.se ** 2
    lab = ex.groupby("lab").apply(lambda g: pd.Series(dict(b=np.average(g.b, weights=g.w), se=np.sqrt(1 / g.w.sum()), nexp=len(g), nb=g.nb.sum())), include_groups=False).reset_index()
    k = len(lab)
    res = dict(n_labs=k, n_exps=len(ex), n_blocks=len(e))
    if k < 1: return None
    z = lab.b.values; v = lab.se.values ** 2
    if k >= 2:
        mu, se, tau2, I2 = p3meta.re_meta(z, v)
        w = 1 / (v + tau2)
        # HKSJ
        q = np.sum(w * (z - mu) ** 2) / (k - 1)
        se_h = np.sqrt(max(q, 1e-12) / np.sum(w)) ; se_h = max(se_h, se) if False else se_h
        tcrit = stats.t.ppf(0.975, k - 1)
        p_h = 2 * stats.t.sf(abs(mu / se_h), k - 1) if se_h > 0 else np.nan
        res.update(mu=mu, se_dl=se, se_hk=se_h, ci_lo=mu - tcrit * se_h, ci_hi=mu + tcrit * se_h, p_hk=p_h,
                   p_dl=2 * stats.norm.sf(abs(mu / se)), tau2=tau2, I2=I2)
        loo = [p3meta.re_meta(np.delete(z, i), np.delete(v, i))[0] for i in range(k)] if k >= 3 else [np.nan]
        res.update(loo_min=float(np.nanmin(loo)), loo_max=float(np.nanmax(loo)))
    else:
        res.update(mu=z[0], se_dl=lab.se.iloc[0], se_hk=np.nan, ci_lo=np.nan, ci_hi=np.nan, p_hk=np.nan, p_dl=np.nan, tau2=np.nan, I2=np.nan, loo_min=np.nan, loo_max=np.nan)
    res.update(labs_pos=int((z > 0).sum()), labs_neg=int((z < 0).sum()), lab_median=float(np.median(z)),
               lab_list=";".join(f"{a}:{b:+.3f}" for a, b in zip(lab.lab, lab.b)))
    return res

def status(m, mu_sign=None):
    """crude status tag from lab-level evidence (documented in report): n_labs>=3 needed for REPLICATES/SUGGESTIVE."""
    if m is None: return "NA"
    k = m["n_labs"]
    if k < 3: return "SINGLE/DUAL-LAB"
    allpos = m["labs_pos"] == k or m["labs_neg"] == k
    if allpos and m["p_hk"] < 0.05: return "CANDIDATE-REPLICATES"
    if allpos: return "SUGGESTIVE"
    if m["I2"] > 0.5 and min(m["labs_pos"], m["labs_neg"]) >= 1: return "HETEROGENEOUS"
    return "NULL/WEAK"
