"""C04 library: aggregate within-pair deltas per transformation class -> block -> lab -> random effects.

obs columns required: key, arm, block, lab, pid, molL, molE, delta (primary effect column, selected by caller).
Unit rules (documented in report):
  * block stage: mean pair delta in the block; n_eff_block = min(n_pairs, nunique(molL), nunique(molE))
    (pairs sharing a molecule are not independent: a star of 20 pairs around one molecule counts as 1).
  * lab stage: block means combined with weights n_eff_block; n_eff_lab = min(distinct pairs, distinct molL, distinct molE over ALL the
    lab's blocks) (the same lipid pair measured in 3 cell lines of one lab is ONE pair for the lab).
  * variance of a lab estimate = s_class^2 / n_eff_lab, s_class = pooled within-block SD of the class (block-demeaned
    deltas, df>=5) else SD of all deltas, floored at 0.2.
  * RE across labs: DerSimonian-Laird (p3meta.re_meta); CI/p with Hartung-Knapp t_{k-1}.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats
import p3meta

S_FLOOR = 0.2


def class_scale(g):
    d = g.delta.values
    bm = g.groupby("block").delta.transform("mean").values
    nb = g.block.nunique()
    df = len(d) - nb
    if df >= 5:
        s = np.sqrt(np.sum((d - bm) ** 2) / df)
    elif len(d) >= 2:
        s = np.std(d, ddof=1)
    else:
        s = 1.0
    return max(float(s), S_FLOOR)


def lab_table(obs):
    """obs -> one row per (key, arm, lab): est, var, n_eff_lab, n_pairs, n_blocks, plus class scale."""
    rows = []
    for (k, arm), g in obs.groupby(["key", "arm"], sort=False):
        s = class_scale(g)
        for lab, gl in g.groupby("lab", sort=False):
            wb = []; mb = []
            for b, gb in gl.groupby("block", sort=False):
                neff = min(gb.pid.nunique(), gb.molL.nunique(), gb.molE.nunique())
                wb.append(neff); mb.append(gb.delta.mean())
            wb = np.array(wb, float); mb = np.array(mb)
            est = float(np.sum(wb * mb) / wb.sum())
            neff_lab = max(1, min(gl.pid.nunique(), gl.molL.nunique(), gl.molE.nunique()))
            rows.append(dict(key=k, arm=arm, lab=lab, est=est, var=s ** 2 / neff_lab, neff=neff_lab,
                             n_pairs=gl.pid.nunique(), n_obs=len(gl), n_blocks=gl.block.nunique(), s=s,
                             nties=int((gl.delta == 0).sum()), npos=int((gl.delta > 0).sum()), nneg=int((gl.delta < 0).sum())))
    return pd.DataFrame(rows)


def re_hk(est, var):
    est = np.asarray(est, float); var = np.asarray(var, float); k = len(est)
    if k == 1:
        return dict(mu=est[0], se=np.sqrt(var[0]), lo=np.nan, hi=np.nan, p=np.nan, p_z=np.nan, tau2=0.0, I2=0.0, k=1)
    mu, se, tau2, I2 = p3meta.re_meta(est, var)
    w = 1 / (var + tau2)
    q = np.sum(w * (est - mu) ** 2) / (k - 1)
    se_hk = np.sqrt(max(q, 1e-12) / np.sum(w))
    t = stats.t.ppf(0.975, k - 1)
    p = 2 * stats.t.sf(abs(mu) / se_hk, k - 1) if se_hk > 0 else np.nan
    pz = 2 * stats.norm.sf(abs(mu) / se) if se > 0 else np.nan     # DL normal-approx p (anti-conservative at small k)
    return dict(mu=mu, se=se_hk, lo=mu - t * se_hk, hi=mu + t * se_hk, p=p, p_z=pz, tau2=tau2, I2=I2, k=k)


def lolo(est, var):
    k = len(est)
    if k < 3: return (np.nan, np.nan)
    v = [re_hk(np.delete(est, i), np.delete(var, i))["mu"] for i in range(k)]
    return (float(np.min(v)), float(np.max(v)))


def summarize(lt, boot=2000, rng=None):
    """lt: lab_table rows of ONE (key, arm)."""
    r = re_hk(lt.est.values, lt["var"].values)
    pos = int((lt.est > 0).sum()); neg = int((lt.est < 0).sum())
    lo, hi = lolo(lt.est.values, lt["var"].values)
    out = dict(k_labs=r["k"], mu=r["mu"], mu_equal=float(np.mean(lt.est.values)), median_scale=float(lt["s"].median()), ci_lo=r["lo"], ci_hi=r["hi"], p_hk=r["p"], p_z=r["p_z"], tau2=r["tau2"], I2=r["I2"],
               labs_pos=pos, labs_neg=neg, lolo_min=lo, lolo_max=hi,
               n_pairs=int(lt.n_pairs.sum()), n_obs=int(lt.n_obs.sum()), n_blocks=int(lt.n_blocks.sum()),
               n_ties=int(lt.nties.sum()), n_dpos=int(lt.npos.sum()), n_dneg=int(lt.nneg.sum()))
    nz = out["n_dpos"] + out["n_dneg"]
    out["frac_pos"] = (out["n_dpos"] + 0.5 * out["n_ties"]) / max(1, nz + out["n_ties"])
    if r["k"] >= 5 and rng is not None:
        e = lt.est.values
        bs = [np.mean(e[rng.integers(0, len(e), len(e))]) for _ in range(boot)]
        out["boot_lo"], out["boot_hi"] = np.percentile(bs, [2.5, 97.5])
    else:
        out["boot_lo"] = out["boot_hi"] = np.nan
    return out
