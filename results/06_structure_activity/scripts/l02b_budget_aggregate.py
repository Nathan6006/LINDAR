"""L02b: aggregate the per-block variance budget (l02) to LAB level (labs equal, blocks equal within lab) with lab-bootstrap CIs, sensitivities,
fraction-of-ceiling reached, and cross-block (identical-lipid) cross-check against stream C's c06 numbers.
Outputs outputs/cache/l02b_lab_budget_{arm}.csv, l02b_overall.csv, l02b_variants.csv, l02b_crossblock.csv, l02b_ceiling_frac.csv
usage: python3 -I l02b_budget_aggregate.py"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3lib
RES = p3lib.OUT
rng = np.random.default_rng(7)
COLS = ["f_noise", "f_noise_abs", "f_recipe_known", "f_chem", "f_unexpl", "ceiling_spearman", "ceiling_spearman_abs", "ceiling_spearman_lo", "ceiling_spearman_hi", "ceiling_spearman_chem",
        "rho_chem_rf", "rho_chemrec_rf", "rho_chem_ridge", "rho_base_tail_total_C", "rho_base_LogP", "r2_chem_rf", "r2_cal_chem_rf", "r2_chemrec_rf", "r2_cal_chemrec_rf",
        "r2_cal_chem_ridge", "pair_tie_share", "mean_rows_per_lipid", "n_lipids"]


def labmean(B, cols=COLS):
    return B.groupby("lab")[cols].mean()


def boot(L, col, nb=4000):
    v = L[col].dropna().values
    bs = [rng.choice(v, len(v)).mean() for _ in range(nb)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def boot_ratio(L, num, den, nb=4000):
    L = L.dropna(subset=[num, den]); a = L[num].values; b = L[den].values
    pt = a.mean() / b.mean(); n = len(a)
    bs = []
    for _ in range(nb):
        i = rng.integers(0, n, n); bs.append(a[i].mean() / b[i].mean())
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), n


ov = []; var = []; cf = []
for arm in ("vitro", "vivo"):
    B = pd.read_csv(os.path.join(RES, f"l02_block_budget_{arm}.csv"))
    B["f_recipe_known"] = B.f_recipe.fillna(0.0)
    B["noise_measured"] = B.sigma2_src != "global"
    B["tie_limited"] = B.pair_tie_share > 0.2
    L = labmean(B); L.to_csv(os.path.join(RES, f"l02b_lab_budget_{arm}.csv"))
    # overall (labs equal)
    for c in COLS:
        m, lo, hi, n = boot(L, c)
        ov.append(dict(arm=arm, quantity=c, mean_over_labs=m, lo=lo, hi=hi, n_labs=n, n_blocks=len(B)))
    # sensitivity cohorts
    cohorts = {"all": B, "clean": B[B.clean], "noise_measured_blocks": B[B.noise_measured], "no_tie_limited": B[~B.tie_limited],
               "recipe_constant_or_identified": B[B.recipe_status.isin(["constant", "identified"])], "caveat_share<0.2": B[B.caveat_share < 0.2],
               "ge50_lipids": B[B.n_lipids >= 50]}
    for nm, S in cohorts.items():
        if S.empty: continue
        Ls = labmean(S)
        for mm in ("chem_rf", "chemrec_rf", "base_tail_total_C"):
            pt, lo, hi, n = boot_ratio(Ls, "rho_" + mm, "ceiling_spearman")
            cf.append(dict(arm=arm, cohort=nm, model=mm, frac_ceiling=pt, lo=lo, hi=hi, n_labs=n, n_blocks=len(S),
                           mean_rho=float(Ls["rho_" + mm].mean()), mean_ceiling=float(Ls.ceiling_spearman.mean())))
        for c in ("f_noise", "f_chem", "f_unexpl", "ceiling_spearman", "rho_chem_rf"):
            m, lo, hi, n = boot(Ls, c)
            var.append(dict(arm=arm, cohort=nm, quantity=c, mean_over_labs=m, lo=lo, hi=hi, n_labs=n, n_blocks=len(S)))
    # noise-assumption variants: ceiling under the lab-bootstrap lo/hi of the pooled noise ratio, C-style absolute z noise
    for tag, col in (("noise_ratio_primary", "ceiling_spearman"), ("noise_abs_C_style", "ceiling_spearman_abs"), ("noise_ratio_boot_lo", "ceiling_spearman_lo"),
                     ("noise_ratio_boot_hi", "ceiling_spearman_hi"), ("recipe_removed_chem_ceiling", "ceiling_spearman_chem")):
        for mm in ("chem_rf", "chemrec_rf", "base_tail_total_C"):
            Bt = B.copy(); Bt["_c"] = Bt[col]
            Lt = labmean(Bt, ["rho_" + mm, "_c"]); pt, lo, hi, n = boot_ratio(Lt, "rho_" + mm, "_c")
            cf.append(dict(arm=arm, cohort="variant:" + tag, model=mm, frac_ceiling=pt, lo=lo, hi=hi, n_labs=n, n_blocks=len(B),
                           mean_rho=float(Lt["rho_" + mm].mean()), mean_ceiling=float(Lt._c.mean())))
pd.DataFrame(ov).to_csv(os.path.join(RES, "l02b_overall.csv"), index=False)
pd.DataFrame(var).to_csv(os.path.join(RES, "l02b_variants.csv"), index=False)
pd.DataFrame(cf).to_csv(os.path.join(RES, "l02b_ceiling_frac.csv"), index=False)

# cross-block (identical lipid) cross-check vs reliability-implied correlation, from stream C's c06_noise_cross_block.csv
X = pd.read_csv(os.path.join(RES, "c06_noise_cross_block.csv"))
rel = {}
for arm in ("vitro", "vivo"):
    B = pd.read_csv(os.path.join(RES, f"l02_block_budget_{arm}.csv")); rel[arm] = dict(zip(B.block, B.rel))
def mapb(arm, b):
    if arm == "vivo": b = b.rsplit("|", 1)[0]
    return rel[arm].get(b, np.nan)
X["rel1"] = [mapb(a, b) for a, b in zip(X.arm, X.block1)]; X["rel2"] = [mapb(a, b) for a, b in zip(X.arm, X.block2)]
X["rho_implied_by_noise"] = np.sqrt(X.rel1 * X.rel2)
X["rho_disattenuated"] = X.rho / X.rho_implied_by_noise
X.to_csv(os.path.join(RES, "l02b_crossblock.csv"), index=False)
g = X.dropna(subset=["rho_implied_by_noise"]).groupby(["arm", "rel"]).agg(n_pairs=("rho", "size"), median_rho=("rho", "median"), median_implied=("rho_implied_by_noise", "median"),
                                                                            median_disatt=("rho_disattenuated", "median"), median_n_common=("n_common", "median"))
g.to_csv(os.path.join(RES, "l02b_crossblock_summary.csv"))
pd.set_option("display.width", 250)
print(pd.DataFrame(ov).round(3).to_string()); print(pd.DataFrame(cf).round(3).to_string()); print(g.round(3))
