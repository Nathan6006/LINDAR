"""Stream N core: rule definitions (pre-declared in inputs/n_rules.md), estimators, aggregation, verdicts.
Own module; p3lib/p3feat/p3meta untouched."""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta
warnings.filterwarnings("ignore")
RES = p3lib.OUT
FEATS = pd.read_csv(os.path.join(RES, "n_features.csv.gz"))
COHORTS = ["all", "clean", "nocav", "chem"]
ADJS = ["raw", "A1", "A2"]


# ---------------------------------------------------------------- data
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


_lt = {}
def lipid_tab(arm, cohort="all"):
    key = (arm, cohort)
    if key in _lt: return _lt[key]
    d = rows(arm, cohort)
    g = d.groupby(["eblock", "IL_SMILES"], sort=False)
    t = g.agg(value=("Experiment_value", "mean"), nrow=("Experiment_value", "size"), lab=("lab", "first"),
              exp=("Experiment_ID", "first"), il_name=("IL_name", "first"), target=("Model_target", "first"),
              route=("Route_of_administration", "first"), cargo=("Cargo", "first"),
              LogP=("LogP", "first"), TPSA=("Topological.Polar.Surface.Area", "first"),
              HA=("Heavy.Atoms", "first")).reset_index()
    t = t.merge(FEATS, on="IL_SMILES", how="left")
    _lt[key] = t
    return t


# ---------------------------------------------------------------- molecular rules (frozen definitions)
def win(x, lo, hi):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), ((x >= lo) & (x <= hi)).astype(float), np.nan)

def _ht(t, x):
    return np.where(t.has_tail.values == 1, np.asarray(x, float), np.nan)

def _b(c):
    return np.asarray(c, float)

MOL = {}  # id -> (xfun, is_binary)
MOL["N01"] = (lambda t: _b(t.n_ester >= 1), True)
MOL["N02"] = (lambda t: _b(t.n_ester >= 1), True)
MOL["N03"] = (lambda t: _ht(t, t.tail_branched), True)
MOL["N04"] = (lambda t: _ht(t, t.tail_dbl_total >= 1), True)
MOL["N05"] = (lambda t: _ht(t, t.n_diene >= 1), True)
MOL["N06"] = (lambda t: np.where(t.n_tails.between(2, 4), (t.n_tails >= 3).astype(float), np.nan), True)
MOL["N07"] = (lambda t: _ht(t, win(t.tail_mean_len, 12, 18)), True)
MOL["N08"] = (lambda t: _ht(t, win(t.tail_total_C, 30, 40)), True)
MOL["N09"] = (lambda t: np.where((t.has_tail == 1) & t.tail_mean_len.between(6, 18), t.tail_mean_len, np.nan), False)
MOL["N10"] = (lambda t: np.where((t.n_amide >= 1) & (t.n_ester == 0), 1.0, np.where((t.n_ester >= 1) & (t.n_amide == 0), 0.0, np.nan)), True)
MOL["N11"] = (lambda t: _b(t.n_disulfide >= 1), True)
MOL["N12"] = (lambda t: _b(t.n_carbonate >= 1), True)
MOL["N13"] = (lambda t: _b(t.n_hydroxyl >= 1), True)
MOL["N14"] = (lambda t: _b(t.n_N_hydroxyethyl >= 1), True)
MOL["N15"] = (lambda t: _b(t.n_aminoalcohol >= 2), True)
MOL["N16"] = (lambda t: _b(t.n_tert >= 1), True)
MOL["N17"] = (lambda t: np.where(t.n_basic >= 1, (t.n_basic >= 2).astype(float), np.nan), True)
MOL["N18"] = (lambda t: _b(t.n_piperazine >= 1), True)
MOL["N19"] = (lambda t: _b(t.n_ring_basic >= 1), True)
MOL["N20"] = (lambda t: _b(t.n_morpholine >= 1), True)
MOL["N21"] = (lambda t: _b(t.n_NMe2 >= 1), True)
MOL["N22"] = (lambda t: _b((t.n_bAE + t.n_bAA) >= 1), True)
MOL["N23"] = (lambda t: _ht(t, t.tail_total_C / t.head_heavy), False)
MOL["N24"] = (lambda t: _ht(t, t.tail_C_frac), False)
MOL["N25"] = (lambda t: (t.LogP / (t.TPSA + 10)).values.astype(float), False)
MOL["N26"] = (lambda t: t.LogP.values.astype(float), False)
MOL["N27"] = (lambda t: t.HA.values.astype(float), False)
MOL["N28"] = (lambda t: win(t.pKa_h5, 6.2, 6.6), True)
MOL["N29"] = (lambda t: win(t.pKa_h5, 8.7, 9.1), True)
# placebos (md5 hashes of SMILES; salts defined here)
import hashlib
def _h(salt, s):
    return int(hashlib.md5((salt + s).encode()).hexdigest()[:8], 16)
def _hash_cont(t, salt):
    return np.array([_h(salt, s) / 0xFFFFFFFF for s in t.IL_SMILES.values])
def _hash_bin(t, salt):
    return np.array([float(_h(salt, s) & 1) for s in t.IL_SMILES.values])
def _hash_fam(t, salt):
    return np.array([float(_h(salt, str(n).split("_")[0]) & 1) for n in t.il_name.values])
MOL["P1"] = (lambda t: _hash_bin(t, "N_P1_"), True)
MOL["P2"] = (lambda t: _hash_cont(t, "N_P2_"), False)
MOL["P3"] = (lambda t: _hash_fam(t, "N_P3_"), True)

LIVER_T = {"liver", "liver_hepatocyte"}
def scope(rid, arm, t):
    if rid in ("N28", "N29") and arm == "vivo":
        return t[t.target.isin(LIVER_T) & (t.route == "intravenous")]
    return t

NO_ADJ = {"N27": {"A1", "A2"}}
A2_EQ_A1 = {"N17"}


# ---------------------------------------------------------------- block estimators
def _rankres(a, Z):
    rz = np.column_stack([np.ones(len(a))] + [stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    ra = stats.rankdata(a)
    b, *_ = np.linalg.lstsq(rz, ra, rcond=None)
    return ra - rz @ b

def mol_block(x, y, covs, binary, min_n=15, minor=5):
    """x,y arrays; covs list of arrays (adjusters) or []. returns dict(rho,n,beta,se) or None"""
    m = np.isfinite(x) & np.isfinite(y)
    for c in covs: m &= np.isfinite(c)
    x, y = x[m], y[m]; covs = [c[m] for c in covs]
    n = len(x)
    if n < min_n: return None
    if binary:
        n1 = int((x == 1).sum()); n0 = int((x == 0).sum())
        if min(n1, n0) < minor: return None
    elif len(np.unique(x)) < 3: return None
    if covs:
        Z = np.column_stack(covs)
        if any(len(np.unique(c)) < 3 for c in covs): return None
        rx = _rankres(x, Z); ry = _rankres(y, Z)
        if rx.std() < 1e-12 or ry.std() < 1e-12: return None
        r = float(np.corrcoef(rx, ry)[0, 1])
        return dict(rho=r, n=n, beta=np.nan, se=np.nan)
    r = stats.spearmanr(x, y)[0]
    if not np.isfinite(r): return None
    xc = x - x.mean(); sxx = (xc ** 2).sum(); b = (xc * (y - y.mean())).sum() / sxx
    res = y - y.mean() - b * xc; s2 = (res ** 2).sum() / (n - 2)
    return dict(rho=float(r), n=n, beta=float(b), se=float(np.sqrt(s2 / sxx)))


def blocks_for_rule(rid, arm, cohort, adj):
    """Return DataFrame of block estimates for a molecular rule."""
    xfun, binary = MOL[rid]
    if adj in NO_ADJ.get(rid, set()): return None
    t = scope(rid, arm, lipid_tab(arm, cohort))
    out = []
    for bk, g in t.groupby("eblock", sort=False):
        x = np.asarray(xfun(g), float)
        covs = []
        if adj in ("A1", "A2"):
            covs.append(g.HA.values.astype(float))
            if adj == "A2" and rid not in A2_EQ_A1:
                covs.append(g.n_basic.values.astype(float))
        r = mol_block(x, g.value.values.astype(float), covs, binary)
        if r: out.append(dict(block=bk, lab=g.lab.iloc[0], **r))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- aggregation
def lab_table(b, scale):
    """b: block rows. scale 'rho' (Fisher z, w=n-3) or 'beta' (w=1/se^2). returns lab rows z,v,nb"""
    if b is None or len(b) == 0: return pd.DataFrame(columns=["lab", "z", "v", "nb"])
    b = b.copy()
    if scale == "rho":
        b = b.dropna(subset=["rho"]); b["e"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    else:
        b = b.dropna(subset=["beta", "se"]); b = b[b.se > 0]; b["e"] = b.beta; b["w"] = 1 / b.se ** 2
    if len(b) == 0: return pd.DataFrame(columns=["lab", "z", "v", "nb"])
    g = b.groupby("lab").apply(lambda q: pd.Series(dict(z=np.average(q.e, weights=q.w), v=1 / q.w.sum(), nb=len(q))), include_groups=False)
    return g.reset_index()


def re_hk(z, v):
    """DL tau2 + HKSJ (modified) CI. returns dict mu, lo, hi, p, I2, tau2, se"""
    z = np.asarray(z, float); v = np.asarray(v, float); K = len(z)
    if K < 2:
        return dict(mu=float(z[0]) if K else np.nan, lo=np.nan, hi=np.nan, p=np.nan, I2=np.nan, tau2=np.nan, se=np.nan)
    mu, se, tau2, I2 = p3meta.re_meta(z, v)
    w = 1 / (v + tau2)
    q = np.sum(w * (z - mu) ** 2) / (K - 1)
    se_hk = np.sqrt(max(1.0, q) / np.sum(w))
    t = stats.t.ppf(0.975, K - 1)
    p = 2 * stats.t.sf(abs(mu / se_hk), K - 1) if se_hk > 0 else np.nan
    return dict(mu=float(mu), lo=float(mu - t * se_hk), hi=float(mu + t * se_hk), p=float(p), I2=float(I2), tau2=float(tau2), se=float(se_hk))


def summarize(L, s, scale):
    """L: lab table. s: predicted sign. returns dict of stats on the z/beta scale (+ rho back-transform)."""
    K = len(L)
    r = dict(K=K, n_blocks=int(L.nb.sum()) if K else 0)
    if K == 0:
        return r
    h = re_hk(L.z.values, L.v.values)
    r.update(mu=h["mu"], lo=h["lo"], hi=h["hi"], p=h["p"], I2=h["I2"])
    r["labs_pos"] = int((L.z > 0).sum()); r["labs_neg"] = int((L.z < 0).sum())
    r["f_pred"] = float(((np.sign(L.z.values) == s)).mean())
    k_pred = int((np.sign(L.z.values) == s).sum())
    r["p_sign_1s"] = float(stats.binomtest(k_pred, K, 0.5, alternative="greater").pvalue)
    if K >= 3:
        lo = []
        for i in range(K):
            m = np.ones(K, bool); m[i] = False
            lo.append(re_hk(L.z.values[m], L.v.values[m])["mu"] if K - 1 >= 2 else L.z.values[m][0])
        r["lolo_min"], r["lolo_max"] = float(min(lo)), float(max(lo))
        r["lolo_all_pred"] = bool(all(np.sign(x) == s for x in lo))
    if scale == "rho":
        for k in ("mu", "lo", "hi", "lolo_min", "lolo_max"):
            if k in r: r[k + "_rho"] = float(np.tanh(r[k]))
    return r


def verdict(r, s, q, noninf=None):
    K = r.get("K", 0)
    if K < 3 or "mu" not in r or not np.isfinite(r.get("mu", np.nan)): return "UNTESTABLE"
    mu, lo, hi, p = r["mu"], r["lo"], r["hi"], r["p"]
    ci_excl = (lo > 0) or (hi < 0)
    pred = s * mu > 0
    if noninf is not None and K >= 5:
        # non-inferiority on rho scale: lower bound of CI > margin, every LOLO > margin
        if np.tanh(lo) > noninf and np.tanh(r.get("lolo_min", -9)) > noninf:
            return "SUPPORTED_NONINF"
    f_opp = float(r["labs_pos"] if s < 0 else r["labs_neg"]) / K  # fraction opposite sign (labs with sign -s)
    if (K >= 5 and pred and ci_excl and r["f_pred"] >= 0.70 and r.get("lolo_all_pred", False) and q <= 0.10): return "SUPPORTED"
    if (K >= 5 and (not pred) and ci_excl and f_opp >= 0.70 and r.get("lolo_all_pred") is not None and
            all(np.sign(x) == -s for x in (r["lolo_min"], r["lolo_max"])) and q <= 0.10): return "OPPOSITE"
    if pred and (p < 0.05 or r["p_sign_1s"] <= 0.10): return "WEAK"
    if (not pred):
        k_opp = int(r["labs_pos"] if s < 0 else r["labs_neg"])
        if p < 0.05 or stats.binomtest(k_opp, K, 0.5, alternative="greater").pvalue <= 0.10: return "WEAK_OPPOSITE"
    return "UNSUPPORTED"


def bh(p):
    return p3meta.bh(np.asarray(p, float))
