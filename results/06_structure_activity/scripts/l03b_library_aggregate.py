"""L03b: aggregate the library simulation: block -> lab (equal blocks within lab) -> mean over labs (labs equal); lab-bootstrap 95% CI (4000);
improvement over random = paired per-lab difference.  Filter cost = fraction of the held-out pool's top-10%/top-1% lipids the filter excludes.
Also: cohorts (audit-clean experiments, non-tie-limited blocks), and an N-relative view (library as fraction of pool).
Outputs outputs/cache/l03b_labmeans.csv, l03b_summary.csv, l03b_improvement.csv, l03b_filter_cost.csv, l03b_variants.csv.  usage: python3 -I l03b_library_aggregate.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3lib, f_common as F
RES = p3lib.OUT
rng = np.random.default_rng(11)
METS = ["best_pct", "p_top10", "hit10", "p_top1", "n_top1", "winner_pct"]
CLEAN = set(F.CLEAN)


def boot(v, nb=4000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    bs = v[rng.integers(0, len(v), (nb, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


S = []; FC = []
for arm in ("vitro", "vivo"):
    s = pd.read_csv(os.path.join(RES, f"l03_sim_{arm}.csv.gz")); s["arm"] = arm
    s["exp"] = s.block.str.split("|").str[0]
    S.append(s)
    f = pd.read_csv(os.path.join(RES, f"l03_filters_{arm}.csv")); f["exp"] = f.block.str.split("|").str[0]; FC.append(f)
S = pd.concat(S); FC = pd.concat(FC)
Q = pd.concat([pd.read_csv(os.path.join(RES, f"l02_block_budget_{a}.csv")).assign(arm=a)[["arm", "block", "pair_tie_share"]] for a in ("vitro", "vivo")])
S = S.merge(Q, on=["arm", "block"], how="left"); S["clean"] = S.exp.isin(CLEAN); S["tie_limited"] = S.pair_tie_share > 0.2
S["lib_frac"] = S.N / S.n_pool

def labmeans(s):
    return s.groupby(["arm", "scenario", "N", "policy", "lab"])[METS + ["lib_frac"]].mean().reset_index()

LM = labmeans(S); LM.to_csv(os.path.join(RES, "l03b_labmeans.csv"), index=False)
rows = []; imp = []
for (arm, scen, N, pol), g in LM.groupby(["arm", "scenario", "N", "policy"]):
    r = dict(arm=arm, scenario=scen, N=N, policy=pol, n_labs=g.lab.nunique(), n_blocks=int(S[(S.arm == arm) & (S.scenario == scen) & (S.N == N) & (S.policy == pol)].block.nunique()),
             mean_lib_frac=float(g.lib_frac.mean()))
    for m in METS:
        mu, lo, hi, n = boot(g[m].values); r[m] = mu; r[m + "_lo"] = lo; r[m + "_hi"] = hi
    rows.append(r)
    if pol != "random":
        base = LM[(LM.arm == arm) & (LM.scenario == scen) & (LM.N == N) & (LM.policy == "random")].set_index("lab")
        gg = g.set_index("lab"); common = gg.index.intersection(base.index)
        ri = dict(arm=arm, scenario=scen, N=N, policy=pol, n_labs=len(common))
        for m in METS:
            d = (gg.loc[common, m] - base.loc[common, m]).values; mu, lo, hi, n = boot(d)
            ri["d_" + m] = mu; ri["d_" + m + "_lo"] = lo; ri["d_" + m + "_hi"] = hi; ri["labs_better_" + m] = int((d > 0).sum())
        # ratio of top-1 expectation
        ri["ratio_n_top1"] = float(gg.loc[common, "n_top1"].mean() / base.loc[common, "n_top1"].mean())
        ri["ratio_hit10"] = float(gg.loc[common, "hit10"].mean() / base.loc[common, "hit10"].mean())
        imp.append(ri)
pd.DataFrame(rows).to_csv(os.path.join(RES, "l03b_summary.csv"), index=False)
pd.DataFrame(imp).to_csv(os.path.join(RES, "l03b_improvement.csv"), index=False)

# filter cost (pool level), lab-level means
cost = []
for arm, g in FC.groupby("arm"):
    for pol in ("greedy", "tmpl", "fixedG"):
        lm = g.groupby("lab")[[f"keep_{pol}", f"recall10_{pol}", f"recall1_{pol}"]].mean()
        for col, nm in ((f"keep_{pol}", "kept_fraction_of_pool"), (f"recall10_{pol}", "top10_retained"), (f"recall1_{pol}", "top1_retained")):
            mu, lo, hi, n = boot(lm[col].values); cost.append(dict(arm=arm, filter=pol, quantity=nm, mean=mu, lo=lo, hi=hi, n_labs=n, n_blocks=len(g)))
        lm["EF10"] = lm[f"recall10_{pol}"] / lm[f"keep_{pol}"].replace(0, np.nan)
        mu, lo, hi, n = boot(lm["EF10"].dropna().values); cost.append(dict(arm=arm, filter=pol, quantity="EF10_labmean_ratio", mean=mu, lo=lo, hi=hi, n_labs=n, n_blocks=len(g)))
pd.DataFrame(cost).to_csv(os.path.join(RES, "l03b_filter_cost.csv"), index=False)
nv = []
for arm, g in FC.groupby("arm"):
    cols = ["frac_pool_novel", "frac_top10_novel"] + [f"recall10_{p}_{k}" for p in ("greedy", "tmpl", "fixedG") for k in ("novel", "known")]
    lm = g.groupby("lab")[cols].mean()
    for c in cols:
        mu, lo, hi, n = boot(lm[c].dropna().values); nv.append(dict(arm=arm, quantity=c, mean=mu, lo=lo, hi=hi, n_labs=n))
pd.DataFrame(nv).to_csv(os.path.join(RES, "l03b_novelty.csv"), index=False)

# variants: clean cohort; non-tie-limited; both for the headline N (24, 96) scenario A and B_latent
var = []
for nm, mask in (("all", np.ones(len(S), bool)), ("clean", S.clean.values), ("no_tie_limited", ~S.tie_limited.values)):
    s = S[mask]
    lm = s.groupby(["arm", "scenario", "N", "policy", "lab"])[METS].mean().reset_index()
    for (arm, scen, N), gg in lm.groupby(["arm", "scenario", "N"]):
        base = gg[gg.policy == "random"].set_index("lab")
        for pol, g in gg.groupby("policy"):
            if pol == "random": continue
            g = g.set_index("lab"); common = g.index.intersection(base.index)
            if len(common) < 2: continue
            r = dict(cohort=nm, arm=arm, scenario=scen, N=N, policy=pol, n_labs=len(common))
            for m in ("p_top1", "n_top1", "hit10", "best_pct", "winner_pct"):
                d = (g.loc[common, m] - base.loc[common, m]).values; mu, lo, hi, n = boot(d)
                r["d_" + m] = mu; r["d_" + m + "_lo"] = lo; r["d_" + m + "_hi"] = hi
            var.append(r)
pd.DataFrame(var).to_csv(os.path.join(RES, "l03b_variants.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
sm = pd.DataFrame(rows)
print(sm[(sm.scenario == "A") & (sm.arm == "vitro")][["N", "policy", "n_labs", "n_blocks", "p_top10", "hit10", "p_top1", "n_top1", "best_pct"]].round(3).to_string())
print(pd.DataFrame(imp).query("scenario=='A' and arm=='vitro'")[["N", "policy", "n_labs", "d_hit10", "d_hit10_lo", "d_hit10_hi", "ratio_hit10", "d_n_top1", "d_n_top1_lo", "d_n_top1_hi", "ratio_n_top1", "labs_better_hit10"]].round(3).to_string())
print(pd.DataFrame(cost).round(3).to_string())
