"""R04d: (a) pairwise tail-count contrasts (3v2, 4v2, 4v3, 5+v4) of REAL tails n_dom6 and of arms, estimators E0/E1/E3/E5, cohorts all/clean/nocav;
(b) number of independent LIBRARIES (fam keys) / labs that carry within-library variation of each key variable.
Outputs outputs/cache/r04d_contrasts.csv, r04d_libcount.csv."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import r_common as R, r_vars as RV

CON = {"3v2": (2, 3, "n_dom6"), "4v2": (2, 4, "n_dom6"), "4v3": (3, 4, "n_dom6"), "5p_v4": (4, 5, "n_dom6"), "arms3v2": (2, 3, "n_arms"), "arms4v2": (2, 4, "n_arms")}
rows = []
for arm in ("vitro", "vivo"):
    for coh in ("all", "clean", "nocav"):
        t = R.lipid_tab(arm, coh)
        for cn, (lo, hi, col) in CON.items():
            def xf(g, lo=lo, hi=hi, col=col):
                v = g[col].values
                return np.where(v >= hi, 1.0, 0.0) if hi != 5 else np.where(v >= 5, 1.0, 0.0)
            def sc(g, lo=lo, hi=hi, col=col):
                v = g[col].values
                return (g.has_tail.values == 1) & ((v == lo) | (v == hi if hi != 5 else v >= 5))
            for en in ("E0_raw", "E1_size", "E3_famFE_size", "E5_cl60FE_size"):
                if coh != "all" and en == "E3_famFE_size": continue
                e = RV.ESTIMATORS[en]
                b = R.block_estimates(t, None, True, adj=e["adj"], strat=e["strat"], scope=sc, xfun=xf)
                if len(b) == 0: continue
                s = R.summarize(b, "rho")
                if s.get("K", 0) == 0: continue
                rows.append(dict(arm=arm, cohort=coh, contrast=cn, estimator=en, K=s["K"], n_blocks=s["n_blocks"], n_lipids=s["n_lipids"], rho=s["est"], lo=s["lo"], hi=s["hi"], p=s["p"],
                                 pos=s["labs_pos"], neg=s["labs_neg"], I2=s["I2"], lolo_min=s["lolo_min"], lolo_max=s["lolo_max"], labs=s["labs"]))
pd.DataFrame(rows).to_csv(os.path.join(R.RES, "r04d_contrasts.csv"), index=False)

# library counts
KEYV = ["dom6_3p_vs_2", "n_dom6", "tail_C_arm", "C_per_arm", "any_dbl", "n_dbl", "dbl_multi_vs_mono", "any_branched", "br_beta", "br_alpha", "br_remote", "br_longarm", "br_methyl",
        "fr_amide_N_alkyl", "fr_ester_alkoxy", "ester_orient", "dN_link_min", "dom_asym", "spacer_C", "arm_OH", "ring_tail"]
VD = {v["name"]: v for v in RV.VARS}
lc = []
for arm in ("vitro", "vivo"):
    t = R.lipid_tab(arm, "all")
    for vn in KEYV:
        v = VD[vn]
        fams = set(); labs = set(); exps = set(); cells = 0
        for bk, g in t.groupby("eblock", sort=False):
            g = g[v["scope"](g)]
            x = np.asarray(v["xfun"](g) if v["xfun"] is not None else g[v["col"]].values, float)
            m = np.isfinite(x); g = g[m].assign(x=x[m])
            for fam, q in g.groupby("fam"):
                lv = q.x.nunique()
                if v["binary"]:
                    ok = lv == 2 and q.x.value_counts().min() >= 2
                else:
                    ok = lv >= 3 and len(q) >= 5
                if ok:
                    fams.add((q.lab.iloc[0], fam)); labs.add(q.lab.iloc[0]); exps.add(q.exp.iloc[0]); cells += 1
        lc.append(dict(arm=arm, var=vn, libraries=len(fams), labs=len(labs), experiments=len(exps), block_library_cells=cells, labs_list=";".join(sorted(labs))))
pd.DataFrame(lc).to_csv(os.path.join(R.RES, "r04d_libcount.csv"), index=False)
print(pd.DataFrame(lc)[lambda d: d.arm == "vitro"].drop(columns="labs_list").to_string())
