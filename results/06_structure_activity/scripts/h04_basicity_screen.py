"""H04: within-block monotone association of computed-basicity descriptors with Experiment_value, lab-level RE.
Descriptors: rule-based (h_pkalib) pk1/pH50/Z(pH)/site counts, H5 consensus (+fragment), n_basic_N.
Controls: raw | size (Heavy.Atoms) | size + n_basic_N.   Cohorts: all, clean (audit), nocaveat, chem.
Arms: vitro; vivo all/liver/spleen/lung (IV + other routes as in blocks).
Outputs outputs/cache/h04_screen.csv, outputs/cache/h04_labsplit.csv
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h_common as hc

DESC = ["pk1", "pH50", "pk2", "pk_min", "pk_mean", "pk_range", "Z4.5", "Z5.5", "Z6.5", "Z7.4", "n_sites_gt74", "n_sites_gt65", "n_sites_gt55",
        "n_sites_lt65", "h5_cons", "h5_frag", "h5_spread", "n_basic_N", "n_sites", "top_nsub", "dist_top2_N"]
CTRL = {"raw": (), "size": ("Heavy.Atoms",), "size_nN": ("Heavy.Atoms", "n_basic_N")}
ARMS = [("vitro", "all"), ("vivo", "all"), ("vivo", "liver"), ("vivo", "spleen"), ("vivo", "lung")]
rows = []; labtabs = []
for arm, grp in ARMS:
    for coh in hc.COHORTS:
        t = hc.target_group(hc.tab(arm, coh), grp)
        if t.empty: continue
        for f in DESC:
            for cn, ctrl in CTRL.items():
                if f in ctrl or (cn == "size_nN" and f in ("n_basic_N",)): continue
                b = hc.blocks_est(t, f, ctrl)
                if len(b) == 0: continue
                s = hc.summarize(b)
                if s is None: continue
                s.update(arm=arm, group=grp, cohort=coh, feature=f, ctrl=cn)
                rows.append(s)
                if cn in ("raw", "size") and coh == "all" and arm == "vitro":
                    L = hc.lab_z(b); L["feature"] = f; L["ctrl"] = cn; L["arm"] = arm; L["group"] = grp; labtabs.append(L)
R = pd.DataFrame(rows)
# BH within (arm, group, cohort, ctrl) family
R["q_bh"] = np.nan
for k, g in R.groupby(["arm", "group", "cohort", "ctrl"]):
    R.loc[g.index, "q_bh"] = hc.bh(g.p.fillna(1).values)
R.to_csv(os.path.join(hc.RES, "h04_screen.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
sub = R[(R.arm == "vitro") & (R.cohort == "all")].pivot_table(index="feature", columns="ctrl", values="mu")
print(sub.round(3))
print(R[(R.arm == "vitro") & (R.cohort == "all") & (R.ctrl == "size_nN")][["feature", "mu", "k", "pos", "neg", "I2", "lolo_min", "lolo_max", "p", "q_bh", "n_blocks"]].round(3).to_string())
pd.concat(labtabs).to_csv(os.path.join(hc.RES, "h04_labz_vitro.csv"), index=False)

# ---- lab-split discovery/validation for the vitro size-adjusted family (200 splits)
L = pd.concat(labtabs); out = []
rng = np.random.default_rng(0)
for ctrl in ("raw", "size"):
    Lc = L[L.ctrl == ctrl]; labs = sorted(Lc.lab.unique()); feats = sorted(Lc.feature.unique())
    for sp in range(300):
        perm = rng.permutation(labs); A = set(perm[: len(labs) // 2]); B = set(perm[len(labs) // 2:])
        disc = []
        for f in feats:
            d = hc.re_from_lab(Lc[(Lc.feature == f) & Lc.lab.isin(A)])
            if d and np.isfinite(d["p"]): disc.append((f, d["mu"], d["p"]))
        if not disc: continue
        q = hc.bh(np.array([x[2] for x in disc]))
        for (f, mu, p), qq in zip(disc, q):
            if qq < 0.1:
                v = hc.re_from_lab(Lc[(Lc.feature == f) & Lc.lab.isin(B)])
                out.append(dict(ctrl=ctrl, split=sp, feature=f, mu_disc=mu, mu_val=v["mu"] if v else np.nan, p_val=v["p"] if v else np.nan))
S = pd.DataFrame(out); S.to_csv(os.path.join(hc.RES, "h04_labsplit_raw.csv"), index=False)
sm = S.groupby(["ctrl", "feature"]).apply(lambda g: pd.Series(dict(n_hits=len(g), sign_keep=(np.sign(g.mu_disc) == np.sign(g.mu_val)).mean(),
        sig_keep=((np.sign(g.mu_disc) == np.sign(g.mu_val)) & (g.p_val < 0.05)).mean())), include_groups=False).reset_index()
sm.to_csv(os.path.join(hc.RES, "h04_labsplit.csv"), index=False)
print(sm.round(2).to_string())
