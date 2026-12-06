"""E06: organ tropism. Within vivo experiments measuring >=2 targets for the same lipids (same strain, same route), per-lipid contrast
between target A and target B:
  pctdiff = pct_A - pct_B   (within-block midrank percentile contrast; valid for every normalization unit)
  zdiff   = value_A - value_B (only where value_normalization_unit=='experiment': the z is shared across targets, i.e. a log10 ratio / sd)
Contrasts: spleen-liver (KJ_2026, QW_2026, YZ_2025, ZH_2023[pct only], GS_2025, AH_2026 [cell-subset means], SW/KG/EH/AH_2026_2 tiny), lung-liver (GS_2025, AH_2026 lung cells vs liver cells).
Association of per-lipid contrast with each feature within experiment (Spearman), experiment -> lab -> RE (p3meta.aggregate). Also potency-adjusted
(partial on mean of the two percentiles) and size-adjusted (partial on Heavy.Atoms). Family: all features. BH. Lab-split reported with its n_labs."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta, e_common as ec

FEATS = ec.feature_list()
GROUPS = {  # AH_2026 cell-subset aggregates
    "spleen": ["spleen", "spleen_B_cell", "spleen_NK_cell", "spleen_T_cell", "spleen_dendritic_cell", "spleen_monocyte"],
    "liver": ["liver", "liver_hepatocyte", "liver_endothelium", "liver_kupffer", "liver_leukocyte"],
    "lung": ["lung", "lung_epithelium", "lung_endothelium", "lung_leukocyte"],
}


def organ_of(t):
    for k, v in GROUPS.items():
        if t in v: return k
    return None


def lipid_organ_table(clean=None, drop_caveat=False, chem_only=False):
    d = ec.rows("vivo")
    if clean is not None: d = d[d.Experiment_ID.isin(clean)]
    if drop_caveat: d = d[~d.caveat]
    if chem_only: d = d[d.design_axis == "chemistry"]
    d = d[d.Route_of_administration == "intravenous"]
    d = d.assign(organ=d.Model_target.map(organ_of)).dropna(subset=["organ"])
    # percentile within (experiment, strain, target block) of lipid-level median; then average over cell subsets within organ
    stored = [c for c in p3meta.stored_cols() if c in d.columns]
    t = d.groupby(["Experiment_ID", "Model_type", "Model_target", "organ", "IL_SMILES"]).agg(value=("Experiment_value", "median"), lab=("lab", "first"), unit=("value_normalization_unit", "first"), **{c: (c, "first") for c in stored}).reset_index()
    t["pct"] = t.groupby(["Experiment_ID", "Model_type", "Model_target"]).value.transform(lambda s: (s.rank() - .5) / len(s))
    o = t.groupby(["Experiment_ID", "Model_type", "organ", "IL_SMILES"]).agg(pct=("pct", "mean"), z=("value", "mean"), lab=("lab", "first"), unit=("unit", "first"), nsub=("pct", "size"), **{c: (c, "first") for c in stored}).reset_index()
    return o


def contrasts(o, A, B):
    a = o[o.organ == A].set_index(["Experiment_ID", "Model_type", "IL_SMILES"]); b = o[o.organ == B].set_index(["Experiment_ID", "Model_type", "IL_SMILES"])
    j = a[["pct", "z", "lab", "unit", "nsub"] + [c for c in p3meta.stored_cols() if c in a.columns]].join(b[["pct", "z", "nsub"]], lsuffix="_A", rsuffix="_B", how="inner").reset_index()
    j["pctdiff"] = j.pct_A - j.pct_B
    j["zdiff"] = np.where(j.unit == "experiment", j.z_A - j.z_B, np.nan)
    j["potency"] = (j.pct_A + j.pct_B) / 2
    # pct of the averaged subsets is no longer uniform; rerank within block of the contrast set so contrast is a true rank difference
    return j.merge(ec.feats().reset_index(), on="IL_SMILES", how="left")


def screen(J, y="pctdiff", adj=None, min_n=12):
    rows = []
    for f in FEATS:
        bl = []
        for (e, m), g in J.groupby(["Experiment_ID", "Model_type"]):
            x = g[f].values.astype(float)
            if f in ("Heavy.Atoms",) and adj == "size": continue
            if adj is None: r = p3meta.rho_block(x, g[y].values, min_n)
            elif adj == "potency": r = ec.partial_multi(x, g[y].values, g[["potency"]].values, min_n)
            elif adj == "size": r = ec.partial_multi(x, g[y].values, g[["Heavy.Atoms"]].values, min_n)
            if r and np.isfinite(y and r[0]): bl.append(dict(block=f"{e}|{m}", lab=g.lab.iloc[0], rho=r[0], n=r[1]))
        a = p3meta.aggregate(pd.DataFrame(bl)) if bl else None
        if a:
            a["feature"] = f
            b = pd.DataFrame(bl); b["z"] = np.arctanh(np.clip(b.rho, -.999, .999)); b["w"] = (b.n - 3).clip(lower=1)
            lz = b.groupby("lab").apply(lambda g: np.average(g.z, weights=g.w), include_groups=False)
            a["p_t"] = float(stats.ttest_1samp(lz.values, 0).pvalue) if len(lz) > 2 else np.nan   # equal-weight lab t-test, k-1 df
            a["rho_labmean"] = float(np.tanh(lz.mean()))
            rows.append(a)
    R = pd.DataFrame(rows)
    if R.empty: return R
    R["q"] = p3meta.bh(R.p_re.fillna(1).values); R["q_t"] = p3meta.bh(R.p_t.fillna(1).values)
    return R


def loo(J, f, y="pctdiff"):
    out = []
    for l in sorted(J.lab.unique()):
        bl = []
        for (e, m), g in J[J.lab != l].groupby(["Experiment_ID", "Model_type"]):
            r = p3meta.rho_block(g[f].values.astype(float), g[y].values, 12)
            if r: bl.append(dict(block=f"{e}|{m}", lab=g.lab.iloc[0], rho=r[0], n=r[1]))
        a = p3meta.aggregate(pd.DataFrame(bl)) if bl else None
        if a: out.append(a["rho_pooled"])
    return (min(out), max(out)) if out else (np.nan, np.nan)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    clean = set(p3lib.audited_clean_experiments())
    res = []; inv = []
    for vn, kw in {"all": {}, "audit_clean": dict(clean=clean), "chem_only": dict(chem_only=True), "drop_caveat": dict(drop_caveat=True)}.items():
        o = lipid_organ_table(**kw)
        for (A, B) in (("spleen", "liver"), ("lung", "liver"), ("lung", "spleen")):
            J = contrasts(o, A, B)
            if J.empty: continue
            for (e, m), g in J.groupby(["Experiment_ID", "Model_type"]):
                inv.append(dict(variant=vn, contrast=f"{A}-{B}", exp=e, model=m, lab=g.lab.iloc[0], lipids=len(g), unit=g.unit.iloc[0],
                                mean_pctdiff=g.pctdiff.mean(), sd_pctdiff=g.pctdiff.std(), corr_pctA_pctB=stats.spearmanr(g.pct_A, g.pct_B)[0] if len(g) > 4 else np.nan,
                                mean_zdiff=g.zdiff.mean() if g.zdiff.notna().any() else np.nan, frac_A_gt_B=(g.pctdiff > 0).mean()))
            for adj in (None, "potency", "size"):
                for y in (("pctdiff", "zdiff") if vn == "all" and adj is None else ("pctdiff",)):
                    if y == "zdiff" and J.zdiff.notna().sum() < 12: continue
                    Jy = J.dropna(subset=[y])
                    R = screen(Jy, y, adj)
                    if R.empty: continue
                    R["variant"] = vn; R["contrast"] = f"{A}-{B}"; R["adj"] = adj or "raw"; R["y"] = y
                    R["n_labs_contrast"] = Jy.lab.nunique(); R["n_exp"] = Jy.groupby(["Experiment_ID", "Model_type"]).ngroups; res.append(R)
    pd.DataFrame(inv).to_csv(os.path.join(ec.RES, "e06_tropism_inventory.csv"), index=False)
    R = pd.concat(res); R.to_csv(os.path.join(ec.RES, "e06_tropism_screen.csv"), index=False)
    print(pd.DataFrame(inv)[lambda d: d.variant == "all"].round(3).to_string())
    top = R[(R.variant == "all") & (R.adj == "raw") & (R.y == "pctdiff")].sort_values("p_t")
    print(top.groupby("contrast").head(12)[["contrast", "feature", "rho_pooled", "n_labs", "n_blocks", "labs_pos", "labs_neg", "I2", "p_re", "q", "p_t", "q_t", "rho_labmean"]].round(4).to_string(index=False))
