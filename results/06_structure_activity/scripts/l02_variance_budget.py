"""L02: variance budget per block (lipid-mean level, the unit stream F models) and the reliability-limited ceiling.

UNIT: per block (p3lib block), the F.build table = one row per lipid (IL_SMILES), value = mean Experiment_value over that lipid's rows, nrow = rows.
Blocks = those with >=15 lipids (F.MIN_N).  V = var of lipid means (ddof=1).

COMPONENTS of V (fractions of V):
 f_noise   : sigma2 * mean_i(1/nrow_i) / V.  sigma2 = pooled within-cell variance of replicate groups (rows with identical block, Model_type,
             recipe key incl. dose, flat lipid; value_is_bound upper/lower dropped).  Source hierarchy (as J02): block (>=10 groups) -> experiment ->
             lab -> arm-global.  'assumed' = the global fallback (no replicate groups at block/exp/lab level).
 f_recipe  : variance of the per-lipid mean recipe effect.  Recipe effects b_r are fitted by an additive lipid-FE + recipe-FE model on the block's rows
             (identified ONLY from lipids measured under >=2 recipes).  recipe_status: 'constant' (1 recipe key) / 'identified' (>=90% of rows have an
             identified recipe) / 'partial' / 'confounded' (several recipes, none identified).  For non-constant blocks an UPPER BOUND is the adjusted R2
             of lipid mean on recipe-dummy composition (recipe_ub), NaN if recipes > lipids/5.
 f_chem    : honest explained share = rho/R2 of stream-F LOLO chem_rf (held-out lab, other labs training) predictions vs lipid means in that block:
             r2_pearson (pred vs z value, in-block calibrated = optimistic) and r2_cal (global slope from OTHER labs, 1 - SSE/SST; can be negative).
 f_unexpl  : 1 - f_noise - f_recipe - f_chem (floored at 0; 'overshoot' flag if the model's r2 exceeds 1-f_noise-f_recipe).
CEILING: rel = 1 - f_noise (clipped).  Pearson ceiling sqrt(rel); Spearman ceiling by simulation: latent T~N(0,1), observed x = sqrt(rel) T + sqrt(1-rel) e, mapped by
 quantile onto the block's OWN empirical value vector (so ties/floors are reproduced), Spearman(T, y_sim), 40 reps.  ceiling_chem uses rel_chem = 1 - f_noise - f_recipe.
Outputs outputs/cache/l02_block_budget_{arm}.csv, l02_lab_budget_{arm}.csv, l02_summary.json
usage: python3 -I l02_variance_budget.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats, sparse
from scipy.sparse.linalg import lsqr
import f_common as F, p3lib

RES = p3lib.OUT
rng = np.random.default_rng(20261124)
RNUM = ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio", "IL_to_nucleicacid_massratio",
        "IL_to_nucleicacid_chargeratio", "Dose_ug_nucleicacid"]
RSTR = ["HL_name", "PEG_name", "CHL_name", "fifthcomponent_name", "Cargo", "Cargo_type", "Aqueous_buffer", "Dialysis_buffer", "Mixing_method", "Model_type"]


def rows_for(arm):
    d = p3lib.load(arm)
    d = d[(d.IL_SMILES != "") & np.isfinite(d.Experiment_value)].copy()
    num = d[RNUM].round(2).astype(str)
    d["rkey"] = d[RSTR].astype(str).agg("|".join, axis=1) + "|" + num.agg("|".join, axis=1)
    d["bound"] = d.value_is_bound.isin(["upper", "lower"])
    return d


def noise_table(d):
    """replicate groups (block, Model_type, recipe key incl. dose, lipid) with >=2 non-bound rows.  var_g = within-group variance.
    ratio_g = var_g / Vrows(block) (row-level variance of the block's non-bound rows; scale-free because z-scales differ between blocks)."""
    nb = d[~d.bound]
    vrows = nb.groupby("block").Experiment_value.var(ddof=1).rename("vrows")
    g = nb.groupby(["block", "rkey", "IL_SMILES"], sort=False).Experiment_value.agg(["size", "var"]).reset_index()
    g = g[g["size"] >= 2]
    meta = d.groupby("block").agg(exp=("Experiment_ID", "first"), lab=("lab", "first")).reset_index()
    g = g.merge(meta, on="block").merge(vrows, on="block"); g["w"] = g["size"] - 1
    g["ratio"] = g["var"] / g["vrows"]
    pool = lambda x: dict(abs=np.average(x["var"], weights=x.w), ratio=np.average(x.ratio, weights=x.w), n=int(len(x)))
    return g, pool(g), {k: {kk: pool(x) for kk, x in g.groupby(k)} for k in ("block", "exp", "lab")}, vrows


def sigma_for(b, exp, lab, glob, sig, vrow, mode="ratio"):
    """returns sigma2 (z^2 units of this block), n_groups, source level.  mode 'ratio' (primary): pooled noise/total ratio x this block's row variance.
    mode 'abs' (C/J-style): pooled absolute z-variance."""
    for k, key in (("block", b), ("exp", exp), ("lab", lab)):
        if key in sig[k] and sig[k][key]["n"] >= 10:
            e = sig[k][key]; return (e["ratio"] * vrow if mode == "ratio" else e["abs"]), e["n"], k
    return (glob["ratio"] * vrow if mode == "ratio" else glob["abs"]), glob["n"], "global"


def recipe_component(x, y_mean_index):
    """x = rows of block (IL_SMILES, rkey, Experiment_value). returns status, n_recipes, n_multi, ident_frac, V_recipe_in_means"""
    nrec = x.rkey.nunique()
    if nrec == 1: return "constant", 1, 0, 1.0, 0.0, 0.0
    lr = x.groupby("IL_SMILES").rkey.nunique()
    multi = lr[lr >= 2].index
    if len(multi) == 0: return "confounded", nrec, 0, 0.0, np.nan, np.nan
    xm = x[x.IL_SMILES.isin(multi)]
    # recipes connected through multi-recipe lipids: component of the bipartite graph; identify largest component
    ids = {r: i for i, r in enumerate(sorted(xm.rkey.unique()))}
    lid = {l: i for i, l in enumerate(sorted(multi))}
    nR, nL = len(ids), len(lid)
    A = sparse.coo_matrix((np.ones(len(xm)), (xm.IL_SMILES.map(lid).values, xm.rkey.map(ids).values)), shape=(nL, nR)).tocsr()
    B = (A.T @ A) > 0
    ncomp, lab_ = sparse.csgraph.connected_components(B, directed=False)
    big = np.argmax(np.bincount(lab_))
    inbig = {r for r, i in ids.items() if lab_[i] == big}
    xb = xm[xm.rkey.isin(inbig)]
    ident_frac = x.rkey.isin(inbig).mean()
    # additive lipid FE + recipe FE (recipe of reference dropped); lsqr
    r_ids = {r: i for i, r in enumerate(sorted(inbig))}
    l_ids = {l: i for i, l in enumerate(sorted(xb.IL_SMILES.unique()))}
    nL2, nR2 = len(l_ids), len(r_ids)
    ri = xb.rkey.map(r_ids).values; li = xb.IL_SMILES.map(l_ids).values
    n = len(xb)
    Xm = sparse.hstack([sparse.coo_matrix((np.ones(n), (np.arange(n), li)), shape=(n, nL2)),
                        sparse.coo_matrix((np.ones(n), (np.arange(n), ri)), shape=(n, nR2))]).tocsr()
    sol = lsqr(Xm, xb.Experiment_value.values, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    b = pd.Series(sol[nL2:], index=sorted(inbig))
    b = b - np.average(b.reindex(x.rkey).dropna().values) if b.notna().any() else b
    # recipe effect per row (unidentified recipes -> mean 0 effect); per-lipid mean of it; variance across ALL lipids of the block
    eff = x.rkey.map(b).fillna(0.0)
    per_lip = eff.groupby(x.IL_SMILES).mean()
    status = "identified" if ident_frac >= 0.90 else ("partial" if ident_frac > 0 else "confounded")
    return status, nrec, len(multi), float(ident_frac), float(np.var(per_lip.values, ddof=1)), float(np.sqrt(np.average((eff.values - eff.values.mean()) ** 2)))


def recipe_ub(x, lipmeans):
    nrec = x.rkey.nunique()
    if nrec == 1: return 0.0
    nl = len(lipmeans)
    if nrec > nl / 5: return np.nan
    D = pd.crosstab(x.IL_SMILES, x.rkey, normalize="index").reindex(lipmeans.index).fillna(0)
    Xd = D.values[:, 1:]
    y = lipmeans.values
    Xd1 = np.hstack([np.ones((nl, 1)), Xd])
    beta, *_ = np.linalg.lstsq(Xd1, y, rcond=None)
    sse = ((y - Xd1 @ beta) ** 2).sum(); sst = ((y - y.mean()) ** 2).sum()
    p = np.linalg.matrix_rank(Xd1) - 1
    r2 = 1 - sse / sst
    return float(max(0.0, 1 - (1 - r2) * (nl - 1) / max(1, nl - 1 - p)))


def sim_ceiling(y, rel, nrep=40):
    """Spearman(T, y_sim) where y_sim quantile-maps sqrt(rel)T+noise onto the block's own empirical values (ties kept)."""
    n = len(y)
    if rel <= 0 or n < 5: return 0.0, 0.0
    ys = np.sort(y); out = []; out_nt = []
    for _ in range(nrep):
        T = rng.standard_normal(n); x = np.sqrt(rel) * T + np.sqrt(1 - rel) * rng.standard_normal(n)
        rk = stats.rankdata(x, method="ordinal") - 1
        ysim = ys[rk]
        out.append(stats.spearmanr(T, ysim)[0]); out_nt.append(stats.spearmanr(T, x)[0])
    return float(np.mean(out)), float(np.mean(out_nt))


def boot_ratio(g, nb=2000):
    labs = g.lab.unique(); out = []
    byl = {l: x for l, x in g.groupby("lab")}
    for _ in range(nb):
        pick = rng.choice(labs, len(labs)); x = pd.concat([byl[l] for l in pick])
        out.append(np.average(x.ratio, weights=x.w))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


summ = {}
for arm in ("vitro", "vivo"):
    d = rows_for(arm)
    g, glob, sig, vrows = noise_table(d)
    t = F.build(arm, "all")
    pr = pd.read_csv(os.path.join(RES, f"l01_lolo_preds_{arm}_all.csv.gz"))
    t = t.merge(pr[["block", "IL_SMILES", "pred_chem_rf", "pred_chemrec_rf", "pred_chem_ridge", "pred_base_tail_total_C", "pred_base_LogP"]], on=["block", "IL_SMILES"], how="left")
    lo_r, hi_r = boot_ratio(g)
    labr = {l: float(np.average(x.ratio, weights=x.w)) for l, x in g.groupby("lab") if len(x) >= 3}
    summ[arm] = dict(ratio_lab_boot_lo=lo_r, ratio_lab_boot_hi=hi_r, lab_ratio_median=float(np.median(list(labr.values()))), lab_ratios=labr, global_sigma2=glob["abs"], global_sd_within=float(np.sqrt(glob["abs"])), global_sd_diff=float(np.sqrt(2 * glob["abs"])), global_ratio=glob["ratio"], n_groups=glob["n"],
                     n_labs_with_rep=int(g.lab.nunique()), n_exps_with_rep=int(g.exp.nunique()))
    # global slope calibration from OTHER labs (pct-scale pred -> z value), per model chem_rf
    CAL = {}
    for m in ("chem_rf", "chemrec_rf", "chem_ridge", "base_tail_total_C", "base_LogP"):
        cen = []
        for bk, ix in t.groupby("block").indices.items():
            tb = t.iloc[ix]; p = tb["pred_" + m].values; v = tb.value.values
            if np.isnan(p).any(): continue
            cen.append((tb.lab.iloc[0], ((p - p.mean()) * (v - v.mean())).sum(), ((p - p.mean()) ** 2).sum()))
        CAL[m] = pd.DataFrame(cen, columns=["lab", "sxy", "sxx"])
    rows_out = []
    dd = {b: x for b, x in d.groupby("block")}
    for bk, ix in t.groupby("block").indices.items():
        tb = t.iloc[ix]; x = dd[bk]
        y = tb.value.values; n = len(y); V = float(np.var(y, ddof=1))
        lab = tb.lab.iloc[0]; exp = tb.exp.iloc[0]
        s2, ng, src = sigma_for(bk, exp, lab, glob, sig, vrows[bk])
        s2a, _, _ = sigma_for(bk, exp, lab, glob, sig, vrows[bk], mode="abs")
        vn = float(s2 * np.mean(1.0 / tb.nrow.values))
        f_noise = min(1.0, vn / V) if V > 0 else np.nan
        f_noise_abs = min(1.0, float(s2a * np.mean(1.0 / tb.nrow.values)) / V)
        status, nrec, nmulti, idf, Vr, sd_eff = recipe_component(x, None)
        lm = pd.Series(y, index=tb.IL_SMILES.values)
        rub = recipe_ub(x, lm)
        f_rec = (min(Vr / V, 1 - f_noise) if np.isfinite(Vr) else np.nan)
        uv, cnt = np.unique(np.round(y, 9), return_counts=True)
        r = dict(block=bk, lab=lab, exp=exp, n_lipids=n, n_rows=len(x), mean_rows_per_lipid=float(tb.nrow.mean()), V=V, sigma2=s2, sigma2_src=src, sigma2_ngroups=ng,
                 noise_measured_at=src, f_noise=f_noise, f_noise_abs=f_noise_abs, vrows=float(vrows[bk]), rel=1 - f_noise, recipe_status=status, n_recipes=nrec, n_multi_recipe_lipids=nmulti,
                 recipe_ident_frac=idf, recipe_sd_effect_rows=sd_eff, f_recipe=f_rec, recipe_ub=rub,
                 pair_tie_share=float((cnt * (cnt - 1) / 2).sum() / (n * (n - 1) / 2)), modal_share=float(cnt.max() / n), n_distinct=len(uv),
                 frac_bound_rows=float(x.bound.mean()), clean=bool(exp in F.CLEAN), caveat_share=float(x.caveat.mean()))
        for m in ("chem_rf", "chemrec_rf", "chem_ridge", "base_tail_total_C", "base_LogP"):
            p = tb["pred_" + m].values
            if np.isnan(p).any() or np.std(p) == 0: r["rho_" + m] = np.nan; continue
            r["rho_" + m] = stats.spearmanr(p, y)[0]
            r["r2_" + m] = stats.pearsonr(p, y)[0] ** 2
            oth = CAL[m][CAL[m].lab != lab]; bb = oth.sxy.sum() / oth.sxx.sum()
            yh = y.mean() + bb * (p - p.mean())
            r["r2_cal_" + m] = 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            r["signed_r_" + m] = stats.pearsonr(p, y)[0]
        rel = max(0.0, 1 - f_noise); fr = 0.0 if not np.isfinite(f_rec) else f_rec
        rel_chem = max(0.0, 1 - f_noise - fr)
        r["ceiling_pearson"] = float(np.sqrt(rel)); r["ceiling_pearson_chem"] = float(np.sqrt(rel_chem))
        r["ceiling_spearman"], r["ceiling_spearman_notie"] = sim_ceiling(y, rel)
        r["ceiling_spearman_abs"], _ = sim_ceiling(y, max(0.0, 1 - f_noise_abs))
        for tag, rr in (("lo", lo_r), ("hi", hi_r)):
            fs = f_noise if src != "global" else (min(1.0, f_noise * rr / glob["ratio"]))
            r["ceiling_spearman_" + tag] = sim_ceiling(y, max(0.0, 1 - fs))[0]; r["f_noise_" + tag] = fs
        r["ceiling_spearman_chem"], _ = sim_ceiling(y, rel_chem)
        fc = r.get("r2_chem_rf", np.nan)
        r["f_chem"] = fc
        r["f_unexpl"] = max(0.0, 1 - f_noise - fr - fc) if np.isfinite(fc) else np.nan
        r["overshoot"] = bool(np.isfinite(fc) and fc > 1 - f_noise - fr)
        rows_out.append(r)
    B = pd.DataFrame(rows_out)
    B["frac_ceiling_chem_rf"] = B.rho_chem_rf / B.ceiling_spearman
    B["frac_ceiling_chemrec_rf"] = B.rho_chemrec_rf / B.ceiling_spearman
    B["frac_ceiling_trivial"] = B.rho_base_tail_total_C / B.ceiling_spearman
    B.to_csv(os.path.join(RES, f"l02_block_budget_{arm}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(arm, len(B), "blocks"); print(summ[arm])
    print(B[["block", "lab", "n_lipids", "V", "sigma2_src", "f_noise", "recipe_status", "f_recipe", "rho_chem_rf", "ceiling_spearman", "f_chem", "f_unexpl"]].round(3).to_string())
json.dump(summ, open(os.path.join(RES, "l02_noise_summary.json"), "w"), indent=1)
