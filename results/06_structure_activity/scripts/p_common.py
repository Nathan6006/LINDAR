"""Stream P shared code: cell table, feature builder, stage-1 block regressions, and the
three-level (lab / experiment / block) multivariate random-effects meta-regression (REML, analytic gradient).
Own module; p3lib/p3feat/p3meta/e_common untouched.
"""
import sys, os, warnings, functools
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats, optimize
import p3lib, p3meta, e_common as ec
warnings.filterwarnings("ignore")
RES = p3lib.OUT

# ------------------------------------------------------------------------------------------ features
PRIMARY = ["size", "n_basic_N", "tailC", "logp_res", "pk1", "nmethyl", "arms6", "unsat", "morph", "ester_amide", "has_tail", "ewg3"]
RECIPE_COV = ["rec_IL", "rec_PEG", "rec_HL"]
UNITS = {"size": "per 10 heavy atoms", "n_basic_N": "per basic N", "tailC": "per 5 hydrophobic C", "logp_res": "per LogP unit (size-resid)",
         "pk1": "per pK unit", "nmethyl": "present", "arms6": "per >=6C arm", "unsat": "per C=C", "morph": "present",
         "ester_amide": "per ester/amide", "has_tail": "present", "ewg3": "per EWG atom<=3 bonds of N",
         "tail_total_C": "per 5 tail C", "h5": "per pK unit (H5)", "pk1_low": "pk1<7.5", "rec_IL": "per 10 mol% IL", "rec_PEG": "per mol% PEG",
         "rec_HL": "per 10 mol% helper", "head_heavy": "per 5 atoms", "logp_raw": "per LogP unit (raw)"}


@functools.lru_cache(maxsize=None)
def mol_table(arm):
    ft = p3meta.feat_table().copy()
    h = pd.read_csv(os.path.join(RES, "h02_mol_basicity.csv.gz"), usecols=["IL_SMILES", "pk1", "h5_basicity_molecular_consensus"])
    ft = ft.merge(h, on="IL_SMILES", how="left")
    # stored LogP per smiles (first), arm-wide
    d = p3lib.load(arm)
    lp = d[d.IL_SMILES != ""].groupby("IL_SMILES")["LogP"].first().rename("LogP_stored")
    ft = ft.merge(lp, on="IL_SMILES", how="inner")
    ft["pk1_imputed"] = ft.pk1.isna().astype(int)
    ft["pk1_f"] = ft.pk1.fillna(ft.pk1.median())
    ft["h5_f"] = ft.h5_basicity_molecular_consensus.fillna(ft.h5_basicity_molecular_consensus.median())
    ok = ft.LogP_stored.notna() & ft.heavy.notna()
    b, a = np.polyfit(ft.heavy[ok], ft.LogP_stored[ok], 1)
    ft["logp_res"] = ft.LogP_stored - (a + b * ft.heavy)
    ft["size"] = ft.heavy / 10.0
    ft["tailC"] = ft.hydrophobic_C_nohet / 5.0
    ft["nmethyl"] = (ft.n_N_with_methyl >= 1).astype(float)
    ft["arms6"] = ft.n_tail_arms6.astype(float)
    ft["unsat"] = ft.tail_dbl_total.astype(float)
    ft["morph"] = (ft.n_morpholine >= 1).astype(float)
    ft["ester_amide"] = (ft.n_ester + ft.n_amide).astype(float)
    ft["has_tail"] = ft.has_tail.astype(float)
    ft["ewg3"] = ft.n_EWG_within3_of_N.astype(float)
    ft["pk1"] = ft.pk1_f
    ft["tail_total_C"] = ft.tail_total_C / 5.0
    ft["h5"] = ft.h5_f
    ft["pk1_low"] = (ft.pk1_f < 7.5).astype(float)
    ft["head_heavy"] = ft.head_heavy / 5.0
    ft["logp_raw"] = ft.LogP_stored
    return ft


FEAT_COLS = ["size", "n_basic_N", "tailC", "logp_res", "pk1", "nmethyl", "arms6", "unsat", "morph", "ester_amide", "has_tail", "ewg3",
             "tail_total_C", "h5", "pk1_low", "head_heavy", "pk1_imputed", "logp_raw"]


def cells(arm, cohort="all"):
    """One row per (eblock, lipid): mean Experiment_value + features + recipe means. cohort in all|clean|flagged_core|noflag_any|nocaveat|chem."""
    d = ec.rows(arm)
    if cohort == "clean":
        d = d[d.Experiment_ID.isin(p3lib.audited_clean_experiments())]
    elif cohort == "dropflag":
        d = d[~d.Experiment_ID.isin(p3lib.flagged_experiments("core"))]
    elif cohort == "dropflag_any":
        d = d[~d.Experiment_ID.isin(p3lib.flagged_experiments("any"))]
    elif cohort == "nocaveat":
        d = d[~d.caveat]
    elif cohort == "chem":
        d = d[d.design_axis == "chemistry"]
    elif cohort == "liver":
        d = d[d.Model_target == "liver"]
    elif cohort != "all":
        raise ValueError(cohort)
    g = d.groupby(["eblock", "IL_SMILES"], sort=False)
    t = g.agg(y=("Experiment_value", "mean"), nrow=("Experiment_value", "size"), lab=("lab", "first"), exp=("Experiment_ID", "first"),
              target=("Model_target", "first"), strain=("Model_type", "first"), route=("Route_of_administration", "first"),
              rec_IL=("IL_molratio", "mean"), rec_PEG=("PEG_molratio", "mean"), rec_HL=("HL_molratio", "mean")).reset_index()
    t["rec_IL"] = t.rec_IL / 10.0
    t["rec_HL"] = t.rec_HL / 10.0
    mt = mol_table(arm)
    t = t.merge(mt[["IL_SMILES"] + FEAT_COLS + ["n_N_with_methyl", "n_morpholine"]], on="IL_SMILES", how="inner")
    return t


# ------------------------------------------------------------------------------------------ stage 1
def _normal_scores(y):
    r = stats.rankdata(y)
    return stats.norm.ppf((r - 0.5) / len(y))


def stage1_block(g, feats, ymode="z", min_n=30, r2max=0.999, minor=3):
    n = len(g)
    if n < min_n:
        return None
    y = g.y.values.astype(float)
    if ymode == "rank":
        y = _normal_scores(y)
    X = g[feats].values.astype(float)
    keep = []
    for j, f in enumerate(feats):
        x = X[:, j]
        if not np.isfinite(x).all():
            continue
        u = np.unique(x)
        if len(u) < 2:
            continue
        if len(u) == 2 and min((x == u[0]).sum(), (x == u[1]).sum()) < minor:
            continue
        if x.std() < 1e-9:
            continue
        keep.append(j)
    if not keep:
        return None
    Xc = X[:, keep] - X[:, keep].mean(0)
    names = [feats[j] for j in keep]
    # greedy collinearity drop (R^2 on the remaining columns > r2max); never drop 'size' first if another candidate exists
    while True:
        p = Xc.shape[1]
        if p == 0:
            return None
        if p == 1:
            if Xc[:, 0].std() < 1e-9:
                return None
            break
        r2 = np.zeros(p)
        for j in range(p):
            o = np.delete(Xc, j, axis=1)
            beta, *_ = np.linalg.lstsq(o, Xc[:, j], rcond=None)
            res = Xc[:, j] - o @ beta
            r2[j] = 1 - (res @ res) / max(Xc[:, j] @ Xc[:, j], 1e-12)
        if r2.max() <= r2max:
            break
        cand = np.where(r2 > r2max)[0]
        # drop the candidate that is not 'size' if possible, else highest R2
        pick = cand[np.argmax(r2[cand])]
        Xc = np.delete(Xc, pick, axis=1); names.pop(pick)
    p = Xc.shape[1]
    yc = y - y.mean()
    if ymode == "sd":
        s = yc.std(ddof=1)
        if s < 1e-9:
            return None
        yc = yc / s
    if n - p - 1 < 10:
        return None
    XtX = Xc.T @ Xc
    try:
        XtXi = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return None
    b = XtXi @ (Xc.T @ yc)
    res = yc - Xc @ b
    s2 = (res @ res) / (n - p - 1)
    S = s2 * XtXi
    return dict(names=names, b=b, S=S, n=n, sigma=float(np.sqrt(s2)), ysd=float(np.std(y, ddof=1)))


def stage1(t, feats, ymode="z", min_n=30, extra_blocks=None):
    """-> list of block records (adds lab, exp, block)."""
    out = []
    for bk, g in t.groupby("eblock", sort=False):
        r = stage1_block(g, feats, ymode, min_n)
        if r is None:
            continue
        r.update(block=bk, lab=g.lab.iloc[0], exp=g.exp.iloc[0])
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------ meta engine
LEVELS = ("lab", "exp", "block")


class Meta:
    """Three-level multivariate RE meta-regression.  records: list of dict(lab, exp, block, names, b, S).
    Parameter vector v = variances (scaled units), ordered [lab_k..., exp_k..., block_k...] over self.feats."""

    def __init__(self, records, feats=None, levels=LEVELS):
        self.levels = tuple(levels)
        if feats is None:
            feats = []
            for r in records:
                for nm in r["names"]:
                    if nm not in feats:
                        feats.append(nm)
        self.feats = [f for f in feats if any(f in r["names"] for r in records)]
        self.K = len(self.feats)
        fi = {f: i for i, f in enumerate(self.feats)}
        # per-feature scale = median SE across blocks
        ses = {f: [] for f in self.feats}
        for r in records:
            for i, nm in enumerate(r["names"]):
                if nm in fi:
                    ses[nm].append(np.sqrt(max(r["S"][i, i], 1e-12)))
        self.scale = np.array([np.median(ses[f]) for f in self.feats])
        self.labs = {}
        for r in records:
            nm = [x for x in r["names"] if x in fi]
            if not nm:
                continue
            idx = [r["names"].index(x) for x in nm]
            L = self.labs.setdefault(r["lab"], [])
            L.append(dict(exp=r["exp"], block=r["block"], f=np.array([fi[x] for x in nm]),
                          b=r["b"][idx] / self.scale[[fi[x] for x in nm]],
                          S=r["S"][np.ix_(idx, idx)] / np.outer(self.scale[[fi[x] for x in nm]], self.scale[[fi[x] for x in nm]]),
                          n=r["n"]))
        self._pack()

    def _pack(self):
        self.P = {}
        for lab, bl in self.labs.items():
            f = np.concatenate([x["f"] for x in bl])
            b = np.concatenate([x["b"] for x in bl])
            N = len(f)
            S = np.zeros((N, N))
            blk = np.zeros(N, int); ex = np.zeros(N, int)
            o = 0
            exps = {}
            for j, x in enumerate(bl):
                k = len(x["f"])
                S[o:o + k, o:o + k] = x["S"]
                blk[o:o + k] = j
                ex[o:o + k] = exps.setdefault(x["exp"], len(exps))
                o += k
            same_f = (f[:, None] == f[None, :]).astype(float)
            M = {}
            lab_ = same_f
            M["lab"] = lab_
            M["exp"] = same_f * (ex[:, None] == ex[None, :])
            M["block"] = same_f * (blk[:, None] == blk[None, :])
            X = np.zeros((N, self.K)); X[np.arange(N), f] = 1.0
            self.P[lab] = dict(f=f, b=b, S=S + 1e-10 * np.eye(N), M=M, X=X, N=N, blk=blk, ex=ex)
        self.labnames = list(self.P)
        self.nlev = len(self.levels)

    # --- likelihood pieces
    def _V(self, p, v):
        V = p["S"].copy()
        for li, lev in enumerate(self.levels):
            vl = v[li * self.K:(li + 1) * self.K]
            V += p["M"][lev] * vl[p["f"]][:, None]
        return V

    def nll(self, v, labs=None, wts=None, reml=True, grad=True):
        labs = self.labnames if labs is None else labs
        K = self.K
        A = np.zeros((K, K)); c = np.zeros(K)
        cache = {}
        ld = 0.0
        for lab in labs:
            p = self.P[lab]
            V = self._V(p, v)
            try:
                Lc = np.linalg.cholesky(V)
            except np.linalg.LinAlgError:
                return (1e12, np.zeros_like(v)) if grad else 1e12
            Vi = np.linalg.inv(V) if True else None
            w = 1.0 if wts is None else wts[lab]
            ld += 2 * np.log(np.diag(Lc)).sum()
            A += w * p["X"].T @ Vi @ p["X"]
            c += w * p["X"].T @ Vi @ p["b"]
            cache[lab] = (Vi, w)
        try:
            beta = np.linalg.solve(A, c)
        except np.linalg.LinAlgError:
            return (1e12, np.zeros_like(v)) if grad else 1e12
        quad = 0.0
        for lab in labs:
            p = self.P[lab]; Vi, w = cache[lab]
            r = p["b"] - p["X"] @ beta
            quad += w * r @ Vi @ r
        sA, ldA = np.linalg.slogdet(A)
        val = 0.5 * (ld + quad + (ldA if reml else 0.0))
        if not grad:
            return val
        Ai = np.linalg.inv(A)
        g = np.zeros_like(v)
        for lab in labs:
            p = self.P[lab]; Vi, w = cache[lab]
            r = p["b"] - p["X"] @ beta
            a = Vi @ r
            Pm = Vi @ p["X"]
            for li, lev in enumerate(self.levels):
                M = p["M"][lev]
                W = Vi * M
                tr = np.bincount(p["f"], weights=W.sum(1), minlength=K)
                qd = np.bincount(p["f"], weights=a * (M @ a), minlength=K)
                gk = 0.5 * (tr - qd)
                if reml:
                    for k in range(K):
                        ik = np.where(p["f"] == k)[0]
                        if len(ik) == 0:
                            continue
                        Pk = Pm[ik]
                        Q = Pk.T @ M[np.ix_(ik, ik)] @ Pk
                        gk[k] -= 0.5 * np.sum(Ai * Q)
                g[li * self.K:(li + 1) * self.K] += w * gk if wts is not None else gk
        return val, g

    def fit(self, labs=None, wts=None, starts=(0.02, 0.3, 2.0), v_init=None, reml=True, maxiter=4000):
        labs = self.labnames if labs is None else [l for l in labs if l in self.P]
        # features present among selected labs
        pres = np.zeros(self.K, bool)
        for lab in labs:
            pres[self.P[lab]["f"]] = True
        res_all = []
        n = self.K * self.nlev
        starts_l = [np.full(n, s) for s in starts]
        if v_init is not None:
            starts_l = [np.asarray(v_init, float)] + starts_l[:1]
        for v0 in starts_l:
            r = optimize.minimize(lambda v: self.nll(v, labs, wts, reml), v0, jac=True, method="L-BFGS-B",
                                  bounds=[(0, 1e4)] * n, options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7))
            res_all.append(r)
        best = min(res_all, key=lambda r: r.fun)
        v = best.x
        out = self.gls(v, labs, wts)
        out["v"] = v
        out["nll"] = float(best.fun)
        out["converged"] = bool(best.success)
        out["msg"] = str(best.message)
        out["start_nll_spread"] = float(max(r.fun for r in res_all) - best.fun)
        out["n_converged_starts"] = int(sum(r.success for r in res_all))
        gnorm = np.abs(self.nll(v, labs, wts, reml)[1])
        # projected gradient: ignore components at the 0 bound with positive gradient
        pg = np.where((v < 1e-9) & (self.nll(v, labs, wts, reml)[1] > 0), 0.0, gnorm)
        out["proj_grad_max"] = float(pg.max())
        out["n_boundary"] = int((v < 1e-6).sum())
        out["labs_used"] = labs
        return out

    def gls(self, v, labs=None, wts=None):
        labs = self.labnames if labs is None else labs
        K = self.K
        A = np.zeros((K, K)); c = np.zeros(K)
        info = {}
        for lab in labs:
            p = self.P[lab]
            Vi = np.linalg.inv(self._V(p, v))
            Al = p["X"].T @ Vi @ p["X"]; cl = p["X"].T @ Vi @ p["b"]
            info[lab] = (Al, cl)
            w = 1.0 if wts is None else wts[lab]
            A += w * Al; c += w * cl
        cov = np.linalg.inv(A)
        beta = cov @ c
        sc = self.scale
        return dict(beta=beta * sc, se=np.sqrt(np.diag(cov)) * sc, cov=cov * np.outer(sc, sc), info=info, feats=self.feats,
                    tau_lab=self._tau(v, "lab"), tau_exp=self._tau(v, "exp"), tau_blk=self._tau(v, "block"))

    def _tau(self, v, lev):
        if lev not in self.levels:
            return np.zeros(self.K)
        i = self.levels.index(lev)
        return np.sqrt(v[i * self.K:(i + 1) * self.K]) * self.scale

    def lab_beta_hat(self, v, lab):
        """GLS estimate of the lab-specific mean slope vector (beta + u) in raw units: for transferability diagnostics."""
        p = self.P[lab]; Vi = np.linalg.inv(self._V(p, v))
        return p["X"].T @ Vi @ p["b"], p["X"].T @ Vi @ p["X"]


def table(fit, feats_label=None):
    f = fit
    z = 1.96
    rows = []
    for i, name in enumerate(f["feats"]):
        b, se, tl = f["beta"][i], f["se"][i], f["tau_lab"][i]
        te, tb = f["tau_exp"][i], f["tau_blk"][i]
        tnew = np.sqrt(se ** 2 + tl ** 2)
        tnew_blk = np.sqrt(se ** 2 + tl ** 2 + te ** 2 + tb ** 2)
        rows.append(dict(feature=name, beta=b, se=se, lo=b - z * se, hi=b + z * se, p=2 * stats.norm.sf(abs(b / se)) if se > 0 else np.nan,
                         tau_lab=tl, tau_exp=te, tau_blk=tb, tau_within_lab=np.sqrt(te ** 2 + tb ** 2),
                         index_lab=abs(b) / tl if tl > 1e-9 else np.inf,
                         pred_lo=b - z * tnew, pred_hi=b + z * tnew, same_sign_lab=float(stats.norm.cdf(abs(b) / tnew)),
                         pred_blk_lo=b - z * tnew_blk, pred_blk_hi=b + z * tnew_blk, same_sign_blk=float(stats.norm.cdf(abs(b) / tnew_blk))))
    return pd.DataFrame(rows)


def fit_records(records, feats=None, levels=LEVELS, **kw):
    m = Meta(records, feats, levels)
    return m, m.fit(**kw)


def n_summary(records):
    labs = sorted({r["lab"] for r in records}); exps = {r["exp"] for r in records}
    return dict(n_blocks=len(records), n_exps=len(exps), n_labs=len(labs), n_lipids=int(sum(r["n"] for r in records)))


def cap_weights(fit, meta, k, cap=0.10, labs=None, tol=1e-9, iters=500):
    """Per-feature information-share water-filling at fixed variance components: scale lab weights w_l in (0,1] so that no lab holds more than
    `cap` of the diagonal information on beta_k. Returns dict lab->w (None if infeasible: fewer than 1/cap labs informing k)."""
    labs = fit["labs_used"] if labs is None else labs
    info = {l: fit["info"][l][0][k, k] for l in labs}
    inf_labs = [l for l in labs if info[l] > 0]
    if len(inf_labs) * cap < 1 - 1e-9:
        return None
    w = {l: 1.0 for l in labs}
    for _ in range(iters):
        tot = sum(w[l] * info[l] for l in inf_labs)
        big = [l for l in inf_labs if w[l] * info[l] / tot > cap + tol]
        if not big:
            break
        # water-filling: set capped labs to exactly cap share, rescale others
        capped = set(big)
        # solve for total T such that capped labs hold cap*T and uncapped keep their weights
        unc = sum(w[l] * info[l] for l in inf_labs if l not in capped)
        newtot = unc / (1 - cap * len(capped)) if cap * len(capped) < 1 else None
        if newtot is None:
            return None
        for l in capped:
            w[l] = cap * newtot / info[l]
    return w


def capped_beta(fit, meta, cap=0.10):
    """beta_k from the joint GLS with lab weights capped for feature k (variance components fixed)."""
    out = []
    K = meta.K
    for k in range(K):
        w = cap_weights(fit, meta, k, cap)
        if w is None:
            out.append((np.nan, np.nan)); continue
        A = sum(w[l] * fit["info"][l][0] for l in fit["labs_used"])
        c = sum(w[l] * fit["info"][l][1] for l in fit["labs_used"])
        # sandwich-free: model-based covariance of weighted estimator = A^-1 (sum w^2 Al) A^-1
        A2 = sum(w[l] ** 2 * fit["info"][l][0] for l in fit["labs_used"])
        Ai = np.linalg.inv(A)
        beta = Ai @ c
        cov = Ai @ A2 @ Ai
        out.append((beta[k] * meta.scale[k], np.sqrt(cov[k, k]) * meta.scale[k]))
    return out


# ------------------------------------------------------------------------------------------ job runner
SPECS = {
    "joint": PRIMARY,
    "joint_tailtotal": [f if f != "tailC" else "tail_total_C" for f in PRIMARY],
    "joint_h5": [f if f != "pk1" else "h5" for f in PRIMARY],
    "joint_pk1low": PRIMARY + ["pk1_low"],
    "joint_recipe": PRIMARY + RECIPE_COV,
}
_rec_cache = {}


def get_records(arm, cohort, feats, ymode="z"):
    key = (arm, cohort, tuple(feats), ymode)
    if key not in _rec_cache:
        t = _cell_cache(arm, cohort)
        _rec_cache[key] = stage1(t, list(feats), ymode)
    return _rec_cache[key]


_cc = {}


def _cell_cache(arm, cohort):
    if (arm, cohort) not in _cc:
        _cc[(arm, cohort)] = cells(arm, cohort)
    return _cc[(arm, cohort)]


def run_job(job):
    """job: dict(arm, cohort, feats(list), ymode, levels, drop_labs, drop_exps, tag). Returns dict(tag, table(DataFrame), diag, n)."""
    arm, cohort = job["arm"], job.get("cohort", "all")
    feats = job["feats"]
    recs = get_records(arm, cohort, feats, job.get("ymode", "z"))
    dl, de = set(job.get("drop_labs", ())), set(job.get("drop_exps", ()))
    recs = [r for r in recs if r["lab"] not in dl and r["exp"] not in de]
    out = dict(tag=job["tag"], job=job)
    if len({r["lab"] for r in recs}) < 3:
        out["error"] = "fewer than 3 labs"; out["n"] = n_summary(recs) if recs else {}
        return out
    try:
        m = Meta(recs, feats=list(feats), levels=job.get("levels", LEVELS))
        fit = m.fit(starts=job.get("starts", (0.02, 0.3, 2.0)))
    except Exception as e:  # report honestly
        out["error"] = repr(e); out["n"] = n_summary(recs)
        return out
    tb = table(fit)
    tb["n_labs_feat"] = [sum(1 for l in m.labnames if (m.P[l]["f"] == i).any()) for i in range(m.K)]
    tb["n_blocks_feat"] = [sum(int((m.P[l]["f"] == i).sum()) for l in m.labnames) for i in range(m.K)]
    out["table"] = tb
    out["diag"] = {k: fit[k] for k in ("converged", "msg", "n_boundary", "proj_grad_max", "start_nll_spread", "n_converged_starts", "nll")}
    out["n"] = n_summary(recs)
    if job.get("cap"):
        cb = capped_beta(fit, m, 0.10)
        out["capped"] = {m.feats[i]: cb[i] for i in range(m.K)}
    if job.get("keep_v"):
        out["v"] = fit["v"]; out["beta"] = fit["beta"]; out["feats"] = fit["feats"]
    return out
