"""Stream O shared engine: block tables on FLAT lipids, fragment matrix access, stratified block statistics
(Mantel-Haenszel log-OR for top10/top25/dead25 and stratified rank-biserial), lab aggregation, DL random effects,
lab-split validation, within-block permutation null. Own code; imports p3lib/p3meta read-only.

Conventions (declared once)
  block   = p3lib block (+ Model_type for vivo, as stream G); blocks kept if >= MIN_BLOCK distinct flat lipids.
  lipid   = flat (stereo-stripped) IL_SMILES; stereo variants collapsed within block (mean value).
  outcome = top10 / top25 (top-q of block by value, fractional tie-aware quota membership) / dead25 (bottom 25%).
  strata  = block x Heavy.Atoms tertile (within block) x n_basic_N class {<=1, 2, >=3}  (size adjustment).
  OR      = Mantel-Haenszel over strata with a Haldane pseudo-stratum (all cells 0.5), RGB variance.
  RB      = stratified rank-biserial (2*AUC-1, van-Elteren-type weights n1*n0), null variance (n+1)/(3 n1 n0).
  block->lab: inverse-variance mean, lab variance = harmonic mean of block variances (conservative; stream G rule).
  lab->pooled: DerSimonian-Laird random effects, each lab once.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
import p3lib, p3meta

RES = p3lib.OUT
CLEAN = set(p3lib.audited_clean_experiments())
MIN_BLOCK = 30
HAND = ["n_basic_N", "tail_total_C", "LogP", "n_tail_arms6", "n_N_with_methyl"]     # the five hand-designed top features
OUT_Q = [0.10, 0.25, 0.25]                                                          # top10, top25, dead25
OUT_SIDE = ["top", "top", "bottom"]
MEAS = ["rb", "or_top10", "or_top25", "or_dead25"]


# ------------------------------------------------------------------ tables
def arm_rows(arm, mode="all"):
    d = p3lib.load(arm).copy()
    if arm == "vivo":
        d["block"] = d["block"] + "|" + d["Model_type"].where(d["Model_type"] != "", "NA")
    if mode == "nocav": d = d[~d.caveat]
    elif mode == "clean": d = d[d.Experiment_ID.isin(CLEAN)]
    elif mode == "chem": d = d[d.design_axis == "chemistry"]
    return d


def frag_index():
    fi = pd.read_csv(os.path.join(RES, "o01_flat_index.csv.gz"))
    fi["row"] = np.arange(len(fi))
    mp = pd.read_csv(os.path.join(RES, "o01_lipids.csv.gz"))
    return fi, mp


def lipid_blocks(arm, mode="all", min_block=MIN_BLOCK):
    """one row per (block, flat lipid): mean value, lab, exp, hand features, size covariates, fragment-matrix row."""
    d = arm_rows(arm, mode)
    lt = p3meta.lipid_table(d)
    fi, mp = frag_index()
    lt = lt.merge(mp, on="IL_SMILES", how="left").merge(fi[["flat", "row"]], on="flat", how="left")
    lt = lt.dropna(subset=["row"])
    keepc = ["Heavy.Atoms", "LogP"] + [c for c in HAND if c not in ("LogP",)] + ["heavy"]
    agg = {"value": "mean", "lab": "first", "exp": "first", "row": "first"}
    for c in keepc:
        if c in lt.columns: agg[c] = "first"
    t = lt.groupby(["block", "flat"], sort=False).agg(agg).reset_index()
    t["row"] = t["row"].astype(int)
    sz = t.groupby("block").value.transform("size")
    t = t[sz >= min_block].reset_index(drop=True)
    t["arm"] = arm
    return t


def residualise(t, cols, extra_size=False, quad=False):
    """within-block OLS residual of value on z-scored covariates (constant columns dropped)."""
    cs = list(cols) + (["Heavy.Atoms"] if extra_size else [])
    res = np.full(len(t), np.nan)
    for bk, ix in t.groupby("block").indices.items():
        g = t.iloc[ix]; y = g.value.values.astype(float)
        cols_ = [np.ones(len(g))]
        for c in cs:
            x = g[c].astype(float).values
            if np.isfinite(x).all() and x.std() > 0:
                xs = (x - x.mean()) / x.std(); cols_.append(xs)
                if quad and len(np.unique(x)) > 6: cols_.append(xs ** 2)
        A = np.column_stack(cols_)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        res[ix] = y - A @ beta
    return res


# ------------------------------------------------------------------ tie-aware quota membership
def quota_weights(v, q, side="top"):
    v = np.asarray(v, float); n = len(v); k = q * n
    s = v if side == "bottom" else -v
    order = np.argsort(s, kind="mergesort"); sv = s[order]
    w = np.zeros(n); i = 0; used = 0.0; bfrac = 0.0
    while i < n and used < k - 1e-12:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]: j += 1
        g = j - i + 1; take = min(g, k - used)
        w[order[i:j + 1]] = take / g; used += take
        if take < g: bfrac = g / n
        i = j + 1
    return w, bfrac


# ------------------------------------------------------------------ block objects
class Block:
    pass


def nb_class(x):
    return np.where(x <= 1, 0, np.where(x == 2, 1, 2))


def make_blocks(t, B, strat_col="Heavy.Atoms"):
    """B: CSR float32 binary matrix [lipid rows x features] (columns already filtered). Returns list of Block."""
    out = []
    for bk, ix in t.groupby("block", sort=True).indices.items():
        g = t.iloc[ix]
        b = Block(); b.name = bk; b.lab = g.lab.iloc[0]; b.exp = g.exp.iloc[0]; b.n = len(g)
        b.value = g.value.values.astype(float)
        b.X = B[g.row.values]
        ha = g[strat_col].values.astype(float)
        r = stats.rankdata(ha, method="average") / (len(ha) + 1)
        tert = np.minimum((r * 3).astype(int), 2)
        nbn = g["n_basic_N"].values.astype(float)
        b.strata = tert * 3 + nb_class(np.nan_to_num(nbn, nan=1.0))
        b.sidx = []
        for s in range(9):
            ii = np.where(b.strata == s)[0]
            if len(ii) >= 4:
                Xs = b.X[ii]
                b.sidx.append((ii, Xs, Xs.T.tocsr()))
        b.nu = len(np.unique(b.value))
        out.append(b)
    return out


def block_stats(b, value, do_or=True):
    """returns dict of arrays over features: rb, rb_var, rb_ok; lor[3], lvar[3], or_ok[3]."""
    F = b.X.shape[1]
    n = b.n
    # --- rank-biserial
    wsum = np.zeros(F); num = np.zeros(F); varnum = np.zeros(F); n1c = np.zeros(F); n0c = np.zeros(F)
    q_ws = []
    if do_or:
        W = np.zeros((n, 3)); bf = np.zeros(3)
        for j in range(3):
            W[:, j], bf[j] = quota_weights(value, OUT_Q[j], OUT_SIDE[j])
        R = np.zeros((F, 3)); S = np.zeros((F, 3)); PR = np.zeros((F, 3)); PSQR = np.zeros((F, 3)); QS = np.zeros((F, 3))
        okc = np.zeros((F, 3)); n1o = np.zeros(F); n0o = np.zeros(F)
    for ii, Xs, XsT in b.sidx:
        ns = len(ii); y = value[ii]
        r = stats.rankdata(y, method="average")
        if do_or:
            Y = np.column_stack([r, W[ii]])
        else:
            Y = r[:, None]
        M = XsT @ Y                                   # F x (1+3)
        n1 = np.asarray(Xs.sum(0)).ravel(); n0 = ns - n1
        both = (n1 > 0) & (n0 > 0)
        U = M[:, 0] - n1 * (n1 + 1) / 2.0
        with np.errstate(all="ignore"):
            auc = U / (n1 * n0)
        w = np.where(both, n1 * n0, 0.0)
        num += w * np.where(both, 2 * auc - 1, 0.0); wsum += w; varnum += w * (ns + 1) / 3.0
        n1c += np.where(both, n1, 0); n0c += np.where(both, n0, 0)
        if do_or:
            T = W[ii].sum(0)                          # 3
            for j in range(3):
                a = M[:, 1 + j]; bb = n1 - a; c = T[j] - a; d = n0 - c
                a = np.clip(a, 0, None); bb = np.clip(bb, 0, None); c = np.clip(c, 0, None); d = np.clip(d, 0, None)
                Rr = a * d / ns; Ss = bb * c / ns; P = (a + d) / ns; Q = (bb + c) / ns
                R[:, j] += Rr; S[:, j] += Ss; PR[:, j] += P * Rr; PSQR[:, j] += P * Ss + Q * Rr; QS[:, j] += Q * Ss
    with np.errstate(all="ignore"):
        rb = num / wsum; rbv = varnum / wsum ** 2
    rb_ok = (n1c >= 5) & (n0c >= 5) & (wsum > 0)
    res = dict(rb=rb, rbv=rbv, rb_ok=rb_ok, n1=n1c)
    if do_or:
        # Haldane pseudo-stratum: a=b=c=d=.5, n=2
        R += 0.125; S += 0.125; PR += 0.0625; PSQR += 0.125; QS += 0.0625
        with np.errstate(all="ignore"):
            lor = np.log(R / S)
            var = PR / (2 * R ** 2) + PSQR / (2 * R * S) + QS / (2 * S ** 2)
        usable = (bf <= 0.5)[None, :] & (b.n >= MIN_BLOCK)
        ok = rb_ok[:, None] & usable
        res.update(lor=lor, lvar=var, or_ok=ok)
    return res


class LabAgg:
    """accumulate block stats into lab-level (Z,V) arrays for measures MEAS."""
    def __init__(self, labs, F, nmeas=4):
        self.labs = labs; self.li = {l: i for i, l in enumerate(labs)}
        L = len(labs)
        self.S1 = np.zeros((L, F, nmeas)); self.SW = np.zeros((L, F, nmeas)); self.NB = np.zeros((L, F, nmeas))

    def add(self, lab, st):
        l = self.li[lab]
        ys = [st["rb"]]; vs = [st["rbv"]]; oks = [st["rb_ok"]]
        if "lor" in st:
            for j in range(3): ys.append(st["lor"][:, j]); vs.append(st["lvar"][:, j]); oks.append(st["or_ok"][:, j])
        for m, (y, v, ok) in enumerate(zip(ys, vs, oks)):
            ok = ok & np.isfinite(y) & np.isfinite(v) & (v > 0)
            iv = np.where(ok, 1.0 / np.where(ok, v, 1), 0.0)
            self.S1[l, :, m] += iv * np.where(ok, y, 0); self.SW[l, :, m] += iv; self.NB[l, :, m] += ok

    def ZV(self):
        with np.errstate(all="ignore"):
            Z = self.S1 / self.SW; V = self.NB / self.SW
        Z[self.SW == 0] = np.nan; V[self.SW == 0] = np.nan
        return Z, V


def run_pass(blocks, labs, value_fn=None, do_or=True, F=None):
    F = blocks[0].X.shape[1]
    agg = LabAgg(labs, F, 4 if do_or else 1)
    for b in blocks:
        v = b.value if value_fn is None else value_fn(b)
        agg.add(b.lab, block_stats(b, v, do_or))
    return agg.ZV()


# ------------------------------------------------------------------ meta
def re_vec(Z, V, minlabs=4):
    ok = np.isfinite(Z) & np.isfinite(V) & (V > 0)
    Zm = np.where(ok, Z, 0.0); W = np.where(ok, 1.0 / np.where(ok, V, 1), 0.0)
    k = ok.sum(0); sw = W.sum(0)
    with np.errstate(all="ignore"):
        muf = (W * Zm).sum(0) / sw
        Q = (W * np.where(ok, (Z - muf), 0.0) ** 2).sum(0)
        c = sw - (W ** 2).sum(0) / sw
        tau2 = np.where((k > 1) & (c > 0), np.maximum(0, (Q - (k - 1)) / c), 0.0)
        Ws = np.where(ok, 1.0 / (np.where(ok, V, 1) + tau2), 0.0)
        mu = (Ws * Zm).sum(0) / Ws.sum(0); se = np.sqrt(1 / Ws.sum(0))
        I2 = np.where((Q > 0) & (k > 1), np.maximum(0, (Q - (k - 1)) / Q), 0.0)
        zs = mu / se; p = 2 * stats.norm.sf(np.abs(zs))
    bad = k < minlabs
    for a in (mu, se, p, I2, zs): a[bad] = np.nan
    pos = (ok & (Z > 0)).sum(0); neg = (ok & (Z < 0)).sum(0)
    return dict(mu=mu, se=se, p=p, I2=I2, k=k, pos=pos, neg=neg, z=zs, tau2=tau2)


def meta_all(Z, V, minlabs=4):
    outs = [re_vec(Z[:, :, j], V[:, :, j], minlabs) for j in range(Z.shape[2])]
    return {k: np.stack([o[k] for o in outs], axis=1) for k in outs[0]}


def bh(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); m = np.isfinite(p)
    if m.sum() == 0: return out
    out[m] = p3meta.bh(p[m]); return out


def lolo(Z, V, minlabs=3):
    L = Z.shape[0]; mus = []; ps = []
    for i in range(L):
        keep = np.ones(L, bool); keep[i] = False
        m = meta_all(Z[keep], V[keep], minlabs); mus.append(m["mu"]); ps.append(m["p"])
    mus = np.array(mus); ps = np.array(ps)
    return np.nanmin(mus, 0), np.nanmax(mus, 0), np.nanmax(ps, 0)


FLOOR = np.array([0.04, np.log(1.3), np.log(1.3), np.log(1.3)])    # |effect| floor for a discovery 'hit'


def split_validation(Z, V, nsplit=200, seed=0, minlabs_half=3):
    """repeated random lab splits. discovery hit: BH q<.05 over fragments (per measure) and |mu|>=FLOOR;
    validated: sign agrees and p<.05 in the held-out half. returns per-fragment/per-measure counts + per-split summaries."""
    rng = np.random.default_rng(seed); L, F, M = Z.shape
    hit = np.zeros((F, M)); val = np.zeros((F, M)); ho = np.zeros((F, M)); hon = np.zeros((F, M))
    nh = np.zeros((nsplit, M)); nv = np.zeros((nsplit, M)); nsign = np.zeros((nsplit, M))
    for s in range(nsplit):
        perm = rng.permutation(L); D = perm[: L // 2]; H = perm[L // 2:]
        md = meta_all(Z[D], V[D], minlabs_half); mh = meta_all(Z[H], V[H], minlabs_half)
        for j in range(M):
            q = bh(md["p"][:, j])
            h = np.isfinite(q) & (q < 0.05) & (np.abs(md["mu"][:, j]) >= FLOOR[j])
            sg = np.sign(md["mu"][:, j])
            same = h & (np.sign(mh["mu"][:, j]) == sg)
            v_ = same & (mh["p"][:, j] < 0.05)
            hit[:, j] += h; val[:, j] += v_
            mm = h & np.isfinite(mh["mu"][:, j]); ho[mm, j] += (sg * mh["mu"][:, j])[mm]; hon[mm, j] += 1
            nh[s, j] = h.sum(); nv[s, j] = v_.sum(); nsign[s, j] = same.sum()
    return dict(hit=hit, val=val, ho=np.where(hon > 0, ho / np.maximum(hon, 1), np.nan), nh=nh, nv=nv, nsign=nsign)
