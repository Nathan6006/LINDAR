"""D12: DOPE vs DSPC re-derivation. (a) naive pooled across experiments: per lipid, mean value in DOPE rows minus mean in DSPC rows (any experiment);
(b) within block (same experiment x cell line) paired by lipid; (c) per lab. Uses the full live corpus (vitro), not only multi-recipe blocks.
Outputs outputs/cache/d12_simpson.csv, d12_simpson_lab.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_common import *
clean = set(p3lib.audited_clean_experiments())
out = []
for arm in ("vitro", "vivo"):
    d = prep(arm); d = d[d.HL_name.isin(["DOPE", "DSPC"]) & (d.lipid != "")]
    # (a) pooled: per lipid, rows
    g = d.groupby(["lipid", "HL_name"]).Experiment_value.mean().unstack()
    both = g.dropna()
    ra = dict(arm=arm, level="pooled_across_experiments", n_lipids=len(both), n_labs=d[d.lipid.isin(both.index)].lab.nunique(), mean_diff=float((both.DOPE - both.DSPC).mean()), median_diff=float((both.DOPE - both.DSPC).median()),
              frac_dope_better=float(((both.DOPE - both.DSPC) > 0).mean()))
    out.append(ra)
    # (b) within block: per block lipid-paired difference
    rows = []
    for bk, gb in d.groupby("block"):
        t = gb.groupby(["lipid", "HL_name"]).Experiment_value.mean().unstack()
        if not {"DOPE", "DSPC"} <= set(t.columns): continue
        t = t.dropna(subset=["DOPE", "DSPC"])
        if len(t) < 1: continue
        df = (t.DOPE - t.DSPC)
        rows.append(dict(arm=arm, block=bk, exp=gb.Experiment_ID.iloc[0], lab=gb.lab.iloc[0], n_lipids=len(t), diff=float(df.mean()), se=float(df.std() / np.sqrt(len(df))) if len(df) > 2 else np.nan, clean=int(gb.Experiment_ID.iloc[0] in clean)))
    R = pd.DataFrame(rows)
    R.to_csv(p3lib.OUT + f"/d12_within_block_{arm}.csv", index=False)
    if len(R):
        # lab-level: lipid-weighted mean of block diffs
        lab = R.groupby("lab").apply(lambda x: pd.Series(dict(diff=np.average(x["diff"], weights=x.n_lipids), n_lipids=int(x.n_lipids.sum()), n_blocks=len(x), exps=",".join(sorted(set(x.exp))))), include_groups=False).reset_index()
        lab["arm"] = arm
        lab.to_csv(p3lib.OUT + f"/d12_simpson_lab_{arm}.csv", index=False)
        out.append(dict(arm=arm, level="within_block_lab_mean", n_lipids=int(R.n_lipids.sum()), n_labs=len(lab), n_blocks=len(R), mean_diff=float(lab["diff"].mean()), median_diff=float(lab["diff"].median()), frac_dope_better=float((lab["diff"] > 0).mean())))
        Rc = R[R.clean == 1]
        if len(Rc):
            labc = Rc.groupby("lab").apply(lambda x: np.average(x["diff"], weights=x.n_lipids), include_groups=False)
            out.append(dict(arm=arm, level="within_block_lab_mean_clean", n_lipids=int(Rc.n_lipids.sum()), n_labs=len(labc), n_blocks=len(Rc), mean_diff=float(labc.mean()), median_diff=float(labc.median()), frac_dope_better=float((labc > 0).mean())))
    # pooled but within-lab (cross-experiment inside a lab)
    rows = []
    for lb, gl in d.groupby("lab"):
        t = gl.groupby(["lipid", "HL_name"]).Experiment_value.mean().unstack()
        if {"DOPE", "DSPC"} <= set(t.columns):
            t = t.dropna(subset=["DOPE", "DSPC"])
            if len(t): rows.append(dict(arm=arm, lab=lb, n_lipids=len(t), diff=float((t.DOPE - t.DSPC).mean())))
    PL = pd.DataFrame(rows); PL.to_csv(p3lib.OUT + f"/d12_pooled_within_lab_{arm}.csv", index=False)
    if len(PL): out.append(dict(arm=arm, level="pooled_within_lab_cross_experiment", n_lipids=int(PL.n_lipids.sum()), n_labs=len(PL), mean_diff=float(PL["diff"].mean()), median_diff=float(PL["diff"].median()), frac_dope_better=float((PL["diff"] > 0).mean())))
O = pd.DataFrame(out); O.to_csv(p3lib.OUT + "/d12_simpson.csv", index=False)
pd.set_option("display.width", 250); print(O.round(3).to_string())
for arm in ("vitro", "vivo"):
    print(pd.read_csv(p3lib.OUT + f"/d12_simpson_lab_{arm}.csv").round(3).to_string()); print(pd.read_csv(p3lib.OUT + f"/d12_pooled_within_lab_{arm}.csv").round(3).to_string())
