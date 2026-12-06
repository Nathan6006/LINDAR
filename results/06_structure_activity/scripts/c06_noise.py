"""C06 noise floor from identical-molecule replicates.
(a) WITHIN-CELL replicates: rows sharing (block, strict recipe, molecule) but with different Formulation_ID (bound rows dropped).
    Reported: SD of a replicate difference (= sqrt(2) * pooled within-cell SD), median |diff|, 95th pct |diff|, in z units and in
    within-block percentile units; per arm, per lab, and excluding the two barcoded/replicated-heavy experiments (AC_2025, AH_2026).
(b) CROSS-BLOCK identical molecules: molecule pairs of blocks sharing >= 8 identical molecules (loose per-block mean z):
    Spearman rho and SD of z-difference, split same-lab/different-experiment, same-experiment/different-cell-line, cross-lab.
(c) null for random pairs inside a block: SD of z difference between two random cells (permutation), the scale an MMP delta is
    compared against.
Writes outputs/cache/c06_noise.json and outputs/cache/c06_noise_cross_block.csv.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, c_common

rng = np.random.default_rng(20261124)
out = {}
cross_rows = []
for arm in ("vitro", "vivo"):
    d = c_common.rows(arm)
    d = d[np.isfinite(d.Experiment_value) & ~d.bound]
    c = c_common.add_pct(c_common.cells(arm))
    # reference distribution per block for row percentiles
    ref = {b: np.sort(g.value.values) for b, g in c[~c.any_bound].groupby("block")}
    g = d.groupby(["block", "recipe", "mol"], sort=False)
    recs = []
    for key, gg in g:
        if len(gg) < 2: continue
        v = gg.Experiment_value.values
        r = ref.get(key[0])
        pv = (np.searchsorted(r, v, "left") + np.searchsorted(r, v, "right")) / 2.0 / len(r) if r is not None and len(r) else np.full(len(v), np.nan)
        recs.append(dict(block=key[0], lab=gg.lab.iloc[0], exp=gg.Experiment_ID.iloc[0], n=len(v), var=np.var(v, ddof=1),
                         pvar=np.var(pv, ddof=1) if np.isfinite(pv).all() else np.nan,
                         ad=[abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]],
                         pad=[abs(a - b) for i, a in enumerate(pv) for b in pv[i + 1:]]))
    R = pd.DataFrame(recs)
    def summ(R):
        if len(R) == 0: return dict(n_cells=0)
        w = R.n - 1
        ad = np.concatenate(R["ad"].values); pad = np.concatenate([x for x in R["pad"].values if len(x)])
        return dict(n_cells=int(len(R)), n_labs=int(R.lab.nunique()), n_exps=int(R.exp.nunique()),
                    sd_within=float(np.sqrt(np.average(R["var"], weights=w))),
                    sd_diff_z=float(np.sqrt(2 * np.average(R["var"], weights=w))),
                    median_absdiff_z=float(np.median(ad)), p95_absdiff_z=float(np.percentile(ad, 95)),
                    sd_diff_pct=float(np.sqrt(2 * np.nanmean(R.pvar))) if R.pvar.notna().any() else np.nan,
                    median_absdiff_pct=float(np.median(pad)) if len(pad) else np.nan,
                    p95_absdiff_pct=float(np.percentile(pad, 95)) if len(pad) else np.nan)
    o = dict(all=summ(R), excl_barcoded=summ(R[~R.exp.isin(["AC_2025", "AH_2026"])]))
    bylab = {lab: summ(gl) for lab, gl in R.groupby("lab")}
    o["by_lab"] = {k: v for k, v in bylab.items() if v["n_cells"] >= 10}
    labsd = [v["sd_diff_z"] for v in o["by_lab"].values()]
    o["median_lab_sd_diff_z"] = float(np.median(labsd)) if labsd else np.nan
    # (c) random pair null within block (loose cell values)
    sds = []
    for b, gb in c[~c.any_bound].groupby("block"):
        v = gb.value.values
        if len(v) < 20: continue
        i = rng.integers(0, len(v), 4000); j = rng.integers(0, len(v), 4000); m = i != j
        sds.append(np.std(v[i[m]] - v[j[m]]))
    o["random_pair_sd_z_median_over_blocks"] = float(np.median(sds)); o["random_pair_sd_z_n_blocks"] = len(sds)
    # (b) cross-block identical molecules
    l = c_common.loose(c); l = l[~l.any_bound]
    piv = {b: gb.set_index("mol") for b, gb in l.groupby("block")}
    blocks = sorted(piv)
    for i, b1 in enumerate(blocks):
        for b2 in blocks[i + 1:]:
            com = piv[b1].index.intersection(piv[b2].index)
            if len(com) < 8: continue
            x = piv[b1].loc[com, "value"].values; y = piv[b2].loc[com, "value"].values
            if np.std(x) == 0 or np.std(y) == 0: continue
            l1, l2 = piv[b1].lab.iloc[0], piv[b2].lab.iloc[0]
            e1, e2 = piv[b1].exp.iloc[0], piv[b2].exp.iloc[0]
            rel = "same_exp_diff_cell" if e1 == e2 else ("same_lab_diff_exp" if l1 == l2 else "cross_lab")
            cross_rows.append(dict(arm=arm, block1=b1, block2=b2, lab1=l1, lab2=l2, rel=rel, n_common=len(com),
                                   rho=stats.spearmanr(x, y)[0], sd_dz=float(np.std(x - y)),
                                   sd_dpct=float(np.std(piv[b1].loc[com, "pct"].values - piv[b2].loc[com, "pct"].values))))
    out[arm] = o
X = pd.DataFrame(cross_rows)
X.to_csv(os.path.join(p3lib.OUT, "c06_noise_cross_block.csv"), index=False)
sm = X.groupby(["arm", "rel"]).agg(n_block_pairs=("rho", "size"), median_rho=("rho", "median"), median_sd_dz=("sd_dz", "median"),
                                   median_n_common=("n_common", "median"), n_labs=("lab1", lambda s: len(set(s) | set(X.loc[s.index, "lab2"])))).reset_index()
out["cross_block_summary"] = sm.to_dict(orient="records")
json.dump(out, open(os.path.join(p3lib.OUT, "c06_noise.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "cross_block_summary"}, indent=1, default=float)[:3500])
print(sm.round(3).to_string())
