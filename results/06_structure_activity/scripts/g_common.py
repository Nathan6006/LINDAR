"""Stream G shared helpers (own code; imports only p3lib / p3meta read-only).
 * block tables per arm (vivo block = p3lib block + Model_type, because p3lib's vivo block omits strain/Model_type)
 * mode filters: all | nocav (drop caveat rows before lipid aggregation) | clean (audited-clean experiments) | chem (design_axis==chemistry)
 * fractional top/dead membership with tie handling (expected membership under random tie-breaking, quota-exact)
 * vectorised DerSimonian-Laird over many rules, lab aggregation
"""
import os, sys, numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3lib, p3meta
from scipy import stats

RES = p3lib.OUT
MIN_BLOCK = 30
CLEAN = set(p3lib.audited_clean_experiments())

FEATS = ["n_ester", "n_amide", "n_carbonate", "n_disulfide", "n_hydroxyl", "n_ether", "n_thioether", "n_aromatic_N",
         "n_piperazine", "n_piperidine", "n_morpholine", "n_cc_double", "n_cc_triple", "n_halogen", "n_primary_amine",
         "n_secondary_amine", "n_tertiary_amine", "n_basic_N", "spacer_total_C", "n_tail_arms6", "n_tails",
         "tail_total_C", "tail_max_len", "tail_min_len", "tail_branch_pts", "tail_branched", "tail_dbl_total", "has_tail",
         "hydrophobic_C_nohet", "head_heavy", "tail_C_frac", "tail_C_per_basicN", "min_N_N_dist", "n_EWG_within3_of_N",
         "n_OH_within3_of_N", "n_N_with_hydroxyethyl", "n_N_with_methyl", "is_cyclic_amine_head", "ring_N_basic",
         "frac_heteroatom", "o_to_n", "Heavy.Atoms", "LogP", "Topological.Polar.Surface.Area", "Rotatable.Bonds",
         "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors", "Rings", "Aromatic.Rings", "Fraction.sp3.Carbons",
         "Molar.Refractivity"]


def arm_rows(arm, mode="all"):
    d = p3lib.load(arm).copy()
    if arm == "vivo":
        d["block"] = d["block"] + "|" + d["Model_type"].where(d["Model_type"] != "", "NA")
    if mode == "nocav":
        d = d[~d.caveat]
    elif mode == "clean":
        d = d[d.Experiment_ID.isin(CLEAN)]
    elif mode == "chem":
        d = d[d.design_axis == "chemistry"]
    return d


def lipid_blocks(arm, mode="all", min_block=MIN_BLOCK):
    """one row per (block, lipid) with mean value + features; blocks with >= min_block lipids."""
    d = arm_rows(arm, mode)
    lt = p3meta.lipid_table(d)
    cav = p3lib.load(arm)
    cav = cav.assign(block=cav["block"] + ("|" + cav["Model_type"].where(cav["Model_type"] != "", "NA") if arm == "vivo" else ""))
    cv = cav.groupby(["block", "IL_SMILES"]).caveat.max().rename("cav_any").reset_index()
    lt = lt.merge(cv, on=["block", "IL_SMILES"], how="left")
    lt["arm"] = arm
    sz = lt.groupby("block").value.transform("size")
    lt = lt[sz >= min_block].reset_index(drop=True)
    cl = pd.read_csv(os.path.join(RES, "f01_clusters.csv.gz"))[["IL_SMILES", "cl05", "cl06", "cl07"]]
    lt = lt.merge(cl, on="IL_SMILES", how="left")
    return lt


def quota_weights(v, q, side="top"):
    """Expected membership of the top (or bottom) q-fraction under random tie-breaking. Sum(w)=q*n exactly.
    returns w (n,), boundary-tie-group fraction."""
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


def re_vec(Z, V, minlabs=3):
    """DerSimonian-Laird over columns. Z,V [labs x rules] (NaN = lab has no estimate). returns dict of arrays."""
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
    for a in (mu, se, p, I2): a[bad] = np.nan
    pos = (ok & (Z > 0)).sum(0); neg = (ok & (Z < 0)).sum(0)
    return dict(mu=mu, se=se, p=p, I2=I2, k=k, pos=pos, neg=neg)


def bh(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); m = np.isfinite(p)
    if m.sum() == 0: return out
    out[m] = p3meta.bh(p[m]); return out
