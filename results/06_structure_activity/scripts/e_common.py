"""Stream E shared helpers (own module; p3lib/p3meta untouched).

Own block definitions (differ from p3lib.load()['block'] in ONE way: vivo blocks here include Model_type,
because p3lib's vivo block (exp|target|route) merges Mouse_APOEko and Mouse_B6 inside AH_2026 and the
lipid_table then averages the two strains.).
  vitro block = Experiment_ID | Model_type (cell line)
  vivo  block = Experiment_ID | Model_type (strain) | Model_target | Route
Items are (block, lipid, cargo): median of Experiment_value over rows (formulation/dose replicates).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta

RES = p3lib.OUT


def rows(arm):
    d = p3lib.load(arm).copy()
    d = d[(d.IL_SMILES != "") & d.Experiment_value.notna()].copy()
    mt = d["Model_type"].where(d["Model_type"] != "", "NA")
    if arm == "vivo":
        tgt = d["Model_target"].where(d["Model_target"] != "", "NA")
        rt = d["Route_of_administration"].where(d["Route_of_administration"] != "", "NA")
        d["eblock"] = d.Experiment_ID + "|" + mt + "|" + tgt + "|" + rt
    else:
        d["eblock"] = d.Experiment_ID + "|" + mt
    d["cargo"] = d["Cargo"].str.casefold()
    return d


def items(arm, clean=None, drop_caveat=False, chem_only=False, by_cargo=True):
    """One row per (eblock, lipid[, cargo]): median value, within-block midrank percentile (0-1], lab, pmid, etc."""
    d = rows(arm)
    if clean is not None:
        d = d[d.Experiment_ID.isin(clean)]
    if drop_caveat:
        d = d[~d.caveat]
    if chem_only:
        d = d[d.design_axis == "chemistry"]
    keys = ["eblock", "IL_SMILES"] + (["cargo"] if by_cargo else [])
    g = d.groupby(keys, sort=False)
    t = g.agg(value=("Experiment_value", "median"), nrow=("Experiment_value", "size"),
              lab=("lab", "first"), exp=("Experiment_ID", "first"), pmid=("Publication_PMID", "first"),
              target=("Model_target", "first"), model=("Model_type", "first"),
              route=("Route_of_administration", "first"), unit=("value_normalization_unit", "first"),
              il_name=("IL_name", "first")).reset_index()
    bk = ["eblock"] + (["cargo"] if by_cargo else [])
    t["n_in_block"] = t.groupby(bk).value.transform("size")
    t["pct"] = (t.groupby(bk).value.rank(method="average") - 0.5) / t.n_in_block   # midrank percentile in (0,1)
    return t


def spearman(x, y, min_n=5):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < min_n or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r = stats.spearmanr(x, y)[0]
    return float(r) if np.isfinite(r) else None


def lab_boot(blocks, B=2000, seed=0, stat="mean"):
    """Lab-level bootstrap CI of the lab-equal-weight mean of per-lab (n-weighted Fisher-z) estimates.
    blocks: DataFrame[lab, rho, n]. Returns (point rho, lo, hi, n_labs)."""
    b = blocks.dropna(subset=["rho"]).copy()
    if b.empty: return (np.nan,) * 3 + (0,)
    b["z"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    lab = b.groupby("lab").apply(lambda g: np.average(g.z, weights=g.w), include_groups=False)
    z = lab.values; k = len(z)
    rng = np.random.default_rng(seed)
    bs = np.array([np.mean(z[rng.integers(0, k, k)]) for _ in range(B)])
    return (float(np.tanh(z.mean())), float(np.tanh(np.percentile(bs, 2.5))), float(np.tanh(np.percentile(bs, 97.5))), k)


def agg(df):
    """lab-level RE meta via p3meta.aggregate (df: lab, block, rho, n)"""
    return p3meta.aggregate(df)


# ---------------------------------------------------------------- organ / cell-class maps
def organ_class(t):
    if t.startswith("liver_") and t not in ("liver_leukocyte",):
        return "liver_cell"
    if t == "liver" or t == "liver_leukocyte": return "liver"
    if t.startswith("spleen_"): return "spleen_cell"
    if t == "spleen": return "spleen"
    if t.startswith("lung_"): return "lung_cell"
    if t == "lung": return "lung"
    if t.startswith("blood_"): return "blood_cell"
    if t == "muscle": return "muscle"
    if t in ("whole_body", "five_organ_sum", "six_organ_sum"): return "sum_whole"
    if t.startswith("lymph") or t == "ear": return "skin_lymph"
    return "other"


# organ groups used for strata (a block can belong to >1 group; 'any' = all)
ORGAN_GROUPS = {
    "liver": lambda t: t in ("liver",),
    "liver_hepatocyte": lambda t: t == "liver_hepatocyte",
    "spleen": lambda t: t in ("spleen",),
    "lung": lambda t: t in ("lung", "lung_epithelium", "lung_endothelium", "lung_leukocyte"),
    "muscle": lambda t: t == "muscle",
    "immune_subsets": lambda t: t.startswith("spleen_") or t.startswith("blood_") or t in ("liver_kupffer", "liver_leukocyte", "lung_leukocyte"),
    "sum_whole": lambda t: t in ("whole_body", "five_organ_sum", "six_organ_sum"),
}
CELL_CLASS = {
    "HepG2": "hepatocyte_like", "mouse_hepatocyte_primary": "hepatocyte_like", "Huh7": "hepatocyte_like",
    "DC2.4": "immune_APC", "BMDC_mouse_primary": "immune_APC", "RAW264.7": "immune_APC", "THP-1": "immune_APC",
    "Jurkat": "T_B_lymphoid", "human_T_lymphocyte_primary": "T_B_lymphoid", "human_CD8_T_lymphocyte_primary": "T_B_lymphoid", "Ramos": "T_B_lymphoid",
    "C2C12": "muscle", "HeLa": "epithelial_cancer", "A549": "epithelial_cancer", "IGROV1": "epithelial_cancer", "PC3": "epithelial_cancer",
    "HEK293T": "HEK", "B16F10": "melanoma", "MC38": "other", "4T1": "other", "HUVEC": "endothelial", "HBE": "airway_epithelial", "BEAS-2B": "airway_epithelial",
    "Neuro2a": "other", "ARPE-19": "other", "NIH-3T3": "other", "INS-1E": "other", "BeWo_b30": "other", "mouse_chondrocyte_primary": "other",
}

_FT = None
def feats():
    global _FT
    if _FT is None:
        _FT = p3meta.feat_table().set_index("IL_SMILES")
    return _FT


def lipid_tab(arm, clean=None, drop_caveat=False, chem_only=False, by_cargo=False, extra_first=()):
    """items() + stored descriptors + mol features, one row per (eblock, lipid[,cargo])."""
    d = rows(arm)
    if clean is not None: d = d[d.Experiment_ID.isin(clean)]
    if drop_caveat: d = d[~d.caveat]
    if chem_only: d = d[d.design_axis == "chemistry"]
    keys = ["eblock", "IL_SMILES"] + (["cargo"] if by_cargo else [])
    stored = [c for c in p3meta.stored_cols() if c in d.columns]
    t = d.groupby(keys, sort=False).agg(value=("Experiment_value", "median"), nrow=("Experiment_value", "size"),
        lab=("lab", "first"), exp=("Experiment_ID", "first"), pmid=("Publication_PMID", "first"), target=("Model_target", "first"),
        model=("Model_type", "first"), route=("Route_of_administration", "first"), unit=("value_normalization_unit", "first"),
        il_name=("IL_name", "first"), **{c: (c, "first") for c in stored}, **{c: (c, "first") for c in extra_first}).reset_index()
    bk = ["eblock"] + (["cargo"] if by_cargo else [])
    t["n_in_block"] = t.groupby(bk).value.transform("size")
    t["pct"] = (t.groupby(bk).value.rank(method="average") - 0.5) / t.n_in_block
    t = t.merge(feats().reset_index(), on="IL_SMILES", how="left", suffixes=("", "_f"))
    return t


def feature_list():
    ft = feats()
    f = [c for c in p3meta.stored_cols() if c != "Heavy.Atoms"] + [c for c in ft.columns]
    return list(dict.fromkeys(f))


def partial_multi(x, y, Z, min_n=15):
    """Spearman partial of x,y given columns of Z (rank-residualised by OLS). Returns (r,n) or None."""
    x = np.asarray(x, float); y = np.asarray(y, float); Z = np.asarray(Z, float).reshape(len(x), -1)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    x, y, Z = x[m], y[m], Z[m]
    if len(x) < min_n or len(np.unique(x)) < 3: return None
    rz = np.column_stack([np.ones(len(x))] + [stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    def res(a):
        a = stats.rankdata(a); b, *_ = np.linalg.lstsq(rz, a, rcond=None); return a - rz @ b
    rx, ry = res(x), res(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12: return None
    return float(np.corrcoef(rx, ry)[0, 1]), len(x)


def pair_frames(vt, vv, relation="pmid", min_n=5):
    """Yield (meta dict, merged frame) for every vitro-block x vivo-block (same cargo class) pair sharing >= min_n exact lipids.
    vt/vv = lipid_tab(by_cargo=True) outputs. relation: 'pmid' same publication | 'any'."""
    out = []
    vvg = {k: g for k, g in vv.groupby(["cargo"])}
    for (bk, cg), g in vt.groupby(["eblock", "cargo"]):
        if (cg,) not in vvg: continue
        cand = vvg[(cg,)]
        if relation == "pmid": cand = cand[cand.pmid == g.pmid.iloc[0]]
        if cand.empty: continue
        gi = g.set_index("IL_SMILES")
        for bk2, h in cand.groupby("eblock"):
            sh = gi.index.intersection(h.IL_SMILES)
            if len(sh) < min_n: continue
            hi = h.set_index("IL_SMILES").loc[sh]; gj = gi.loc[sh]
            m = gj[["value", "pct", "n_in_block"]].add_suffix("_vitro").join(hi[["value", "pct", "n_in_block"]].add_suffix("_vivo"))
            m = m.join(gj[[c for c in gj.columns if c not in ("value", "pct", "n_in_block")]].drop(columns=[c for c in ("lab", "exp", "pmid", "target", "model", "route", "unit", "eblock", "cargo") if c in gj.columns]))
            meta = dict(vitro_block=bk, vivo_block=bk2, cargo=cg, lab_vitro=g.lab.iloc[0], lab=h.lab.iloc[0], pmid_vitro=g.pmid.iloc[0], pmid_vivo=h.pmid.iloc[0],
                        exp_vitro=g.exp.iloc[0], exp_vivo=h.exp.iloc[0], cell=g.model.iloc[0], strain=h.model.iloc[0], target=h.target.iloc[0], route=h.route.iloc[0],
                        n=len(sh), n_vitro_block=int(g.n_in_block.iloc[0]), n_vivo_block=int(h.n_in_block.iloc[0]), unit_vivo=h.unit.iloc[0])
            out.append((meta, m.reset_index()))
    return out
