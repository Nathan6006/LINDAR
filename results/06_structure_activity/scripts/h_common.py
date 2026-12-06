"""Stream H shared helpers (own module; p3lib/p3feat/p3meta/e_common untouched).
Blocks: e_common.lipid_tab block ('eblock') = vitro Experiment|cell line ; vivo Experiment|strain|target|route (E's fix).
Per (eblock, lipid) value = median Experiment_value over rows. Unit of replication = lab.
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta, e_common as ec
warnings.filterwarnings("ignore")
RES = p3lib.OUT
H02 = None


def h02():
    global H02
    if H02 is None:
        H02 = pd.read_csv(os.path.join(RES, "h02_mol_basicity.csv.gz"))
        H02["h5_cons"] = H02["h5_basicity_molecular_consensus"]
        H02["h5_frag"] = H02["h5_basicity_fragment_consensus"]
        H02["h5_spread"] = H02["h5_basicity_molecular_spread"]
        H02["pH50"] = H02["ens_pH50"]
        for p in ("4.5", "5.5", "6.5", "7.4"):
            H02["Z" + p] = H02["ens_Z" + p]
        H02["n_sites_gt74"] = H02["n_sites_pk_gt7.4"]; H02["n_sites_gt65"] = H02["n_sites_pk_gt6.5"]
        H02["n_sites_gt55"] = H02["n_sites_pk_gt5.5"]; H02["n_sites_lt65"] = H02["n_sites_pk_lt6.5"]
        H02["perm_cation"] = ((H02.n_quat_rule.fillna(0) + H02.n_imidazolium.fillna(0)) > 0).astype(int)
    return H02


COHORTS = {"all": {}, "clean": {"clean": True}, "nocaveat": {"drop_caveat": True}, "chem": {"chem_only": True}}
_cache = {}


def tab(arm, cohort="all"):
    key = (arm, cohort)
    if key in _cache:
        return _cache[key]
    kw = dict(COHORTS[cohort])
    if kw.pop("clean", False):
        kw["clean"] = p3lib.audited_clean_experiments()
    t = ec.lipid_tab(arm, **kw)
    t = t.merge(h02(), on="IL_SMILES", how="left", suffixes=("", "_h"))
    t["rank_size"] = t.groupby("eblock")["Heavy.Atoms"].rank()
    _cache[key] = t
    return t


def target_group(t, grp):
    if grp == "all":
        return t
    f = ec.ORGAN_GROUPS[grp]
    return t[t.target.map(f)]


def partial2(x, y, Z, min_n=15, min_levels=2):
    """Spearman partial of x,y given columns of Z (rank-residualised by OLS); works for binary x (>=2 levels)."""
    x = np.asarray(x, float); y = np.asarray(y, float); Z = np.asarray(Z, float).reshape(len(x), -1)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    x, y, Z = x[m], y[m], Z[m]
    if len(x) < min_n or len(np.unique(x)) < min_levels: return None
    rz = np.column_stack([np.ones(len(x))] + [stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    def res(a):
        a = stats.rankdata(a); b, *_ = np.linalg.lstsq(rz, a, rcond=None); return a - rz @ b
    rx, ry = res(x), res(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12: return None
    return float(np.corrcoef(rx, ry)[0, 1]), len(x)


def blocks_est(t, f, ctrl=(), min_n=15, min_levels=3, minor=0):
    """within-block Spearman (or partial given ctrl columns) of feature f vs value. returns DataFrame lab, block, rho, n."""
    out = []
    for bk, g in t.groupby("eblock"):
        x = g[f].values.astype(float)
        if minor:
            xv = x[np.isfinite(x)]
            if len(xv) < min_n or len(np.unique(xv)) != 2 or min((xv == np.unique(xv)[0]).sum(), (xv == np.unique(xv)[1]).sum()) < minor:
                continue
        if ctrl:
            r = partial2(x, g.value.values, g[list(ctrl)].values.astype(float), min_n, min_levels)
        else:
            r = p3meta.rho_block(x, g.value.values.astype(float), min_n, min_levels)
        if r:
            out.append(dict(block=bk, lab=g.lab.iloc[0], rho=r[0], n=r[1]))
    return pd.DataFrame(out)


def lab_z(b):
    """block rows -> lab rows (n-weighted Fisher z)."""
    if b is None or len(b) == 0:
        return pd.DataFrame(columns=["lab", "z", "w", "nb"])
    b = b.dropna(subset=["rho"]).copy()
    b["z"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    return b.groupby("lab").apply(lambda g: pd.Series(dict(z=np.average(g.z, weights=g.w), w=g.w.sum(), nb=len(g))), include_groups=False).reset_index()


def re_from_lab(L):
    k = len(L)
    if k == 0:
        return None
    if k == 1:
        return dict(mu=float(np.tanh(L.z.iloc[0])), se=np.nan, I2=0.0, k=1, p=np.nan, pos=int(L.z.iloc[0] > 0), neg=int(L.z.iloc[0] < 0))
    mu, se, tau2, I2 = p3meta.re_meta(L.z.values, 1 / L.w.values)
    zz = mu / se if se > 0 else np.nan
    return dict(mu=float(np.tanh(mu)), se=float(se), I2=float(I2), k=k, p=float(2 * stats.norm.sf(abs(zz))) if np.isfinite(zz) else np.nan,
                pos=int((L.z > 0).sum()), neg=int((L.z < 0).sum()))


def summarize(b, lolo=True):
    """block table -> dict with lab-level RE, sign counts, LOLO range."""
    L = lab_z(b)
    r = re_from_lab(L)
    if r is None:
        return None
    r.update(n_blocks=len(b), n_lipids=int(b.n.sum()), n_exps=b.block.str.split("|").str[0].nunique())
    if lolo and len(L) > 2:
        mus = [re_from_lab(L[L.lab != l])["mu"] for l in L.lab]
        r["lolo_min"], r["lolo_max"] = float(min(mus)), float(max(mus))
    else:
        r["lolo_min"] = r["lolo_max"] = np.nan
    mx = L.assign(a=L.z.abs()).sort_values("a").tail(1)
    r["max_lab_share_w"] = float(L.w.max() / L.w.sum())
    return r


def bh(p):
    return p3meta.bh(np.asarray(p, float))


_bm = {}
def block_meta(arm):
    """eblock -> cargo, median dose, modal helper lipid, cell class (vitro), n rows."""
    if arm in _bm: return _bm[arm]
    d = ec.rows(arm)
    g = d.groupby("eblock").agg(cargo=("cargo", lambda s: s.mode().iloc[0]), dose=("Dose_ug_nucleicacid", "median"),
                                 hl=("HL_name", lambda s: s.mode().iloc[0] if len(s.mode()) else ""), nrow=("Experiment_value", "size"),
                                 strain=("Model_type", "first"), route_=("Route_of_administration", "first"))
    _bm[arm] = g
    return g
