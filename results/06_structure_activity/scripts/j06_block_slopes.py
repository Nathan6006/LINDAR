"""J06: per-block (experiment x cell line) descriptor slopes, vitro.  One row per block x descriptor x adjustment.
 slope = Spearman(descriptor, per-lipid mean Experiment_value) over lipids of the block (>=15 lipids, >=2 descriptor levels; non-bound rows only);
 adj='size': partial Spearman given Heavy.Atoms rank.  Also stores n distinct values (ties), method, cell, dose, cargo, lab.
 Descriptors (family size 12): n_basic_N, tail_total_C, n_tail_arms6, tail_dbl_total, n_hydroxyl, n_ester, min_N_ester_dist, LogP,
 Topological.Polar.Surface.Area, head_heavy, has_tail, Heavy.Atoms.
Output outputs/cache/j06_block_slopes.csv.gz   Run: python3 -I results/06_structure_activity/scripts/j06_block_slopes.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import j_common as J, p3lib, p3meta
DESC = ["n_basic_N", "tail_total_C", "n_tail_arms6", "tail_dbl_total", "n_hydroxyl", "n_ester", "min_N_ester_dist", "LogP",
        "Topological.Polar.Surface.Area", "head_heavy", "has_tail", "Heavy.Atoms"]
d = p3lib.load("vitro"); d = d[(d.IL_SMILES != "") & np.isfinite(d.Experiment_value) & ~d.value_is_bound.isin(["upper", "lower"])]
lt = p3meta.lipid_table(d, extra=("Dose_ug_nucleicacid", "Cargo", "Cargo_type", "Experiment_method", "Model_type", "design_axis", "caveat"))
lt["heavy"] = lt["Heavy.Atoms"]
rows = []
for b, g in lt.groupby("block"):
    if len(g) < 15: continue
    y = g.value.values
    size = g["Heavy.Atoms"].values.astype(float)
    meta = dict(block=b, lab=g.lab.iloc[0], exp=g.exp.iloc[0], cell=g.Model_type.iloc[0], cls=J.cls(g.Model_type.iloc[0]),
                dose=g.Dose_ug_nucleicacid.median(), dose_n_levels=g.Dose_ug_nucleicacid.nunique(), cargo=g.Cargo.iloc[0], method=g.Experiment_method.iloc[0],
                axis=";".join(sorted(g.design_axis.unique())), n=len(g), n_distinct=len(np.unique(np.round(y, 9))),
                tie_share=float(sum(c * (c - 1) / 2 for c in np.unique(np.round(y, 9), return_counts=True)[1]) / (len(y) * (len(y) - 1) / 2)),
                caveat_share=float(g.caveat.mean()))
    for f in DESC:
        x = g[f].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 15 or len(np.unique(x[m])) < 2: continue
        if len(np.unique(x[m])) >= 2:
            r = stats.spearmanr(x[m], y[m])[0]
            rows.append(dict(meta, feature=f, adj="raw", rho=r, nn=int(m.sum())))
            if f != "Heavy.Atoms":
                pr = p3meta.partial_rank(x, y, size) if len(np.unique(x[m])) >= 3 else None
                if pr is None and len(np.unique(x[m])) == 2:   # binary: closed-form partial via rank residuals
                    mm = m & np.isfinite(size)
                    if mm.sum() >= 15 and np.std(size[mm]) > 0:
                        rx, ry, rz = [stats.rankdata(v[mm]) for v in (x, y, size)]
                        res = lambda a, c: a - np.polyval(np.polyfit(c, a, 1), c)
                        pr = (np.corrcoef(res(rx, rz), res(ry, rz))[0, 1], int(mm.sum()))
                if pr: rows.append(dict(meta, feature=f, adj="size", rho=pr[0], nn=pr[1]))
S = pd.DataFrame(rows)
S.to_csv(J.RES + "/j06_block_slopes.csv.gz", index=False)
print(S.shape, S.block.nunique(), "blocks;", S.lab.nunique(), "labs")
print(S.groupby(["feature", "adj"]).rho.agg(["count", "median"]).round(2).to_string())
