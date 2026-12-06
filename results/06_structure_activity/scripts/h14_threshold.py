"""H14: threshold (hinge) scan on the ABSOLUTE computed-basicity axis: binary x = [strongest-site basicity < thr] vs >= thr, within block, lab-level RE
(rank-biserial rho and dz in block-z units), controls size / size+n_basic_N.  Descriptors pk1 (rule) and h5_cons (H5).  A fixed optimum would show up as
a hinge with sign change between low and high ends; a saturating (monotone) rule as a one-sided low-basicity penalty.
Also: slope of pk1 among lipids already above thr (is the monotone effect only the low tail?).
Outputs outputs/cache/h14_threshold.csv
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h_common as hc
from h06_architecture import blocks_dz, re_dz
rows = []
for arm, grp in (("vitro", "all"), ("vivo", "all"), ("vivo", "liver")):
    for coh in ("all", "clean", "nocaveat", "chem"):
        t0 = hc.target_group(hc.tab(arm, coh), grp).copy()
        for f in ("pk1", "h5_cons"):
            thrs = (6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0) if f == "pk1" else (6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5)
            for thr in thrs:
                t0["lowb"] = (t0[f] < thr).astype(float).where(t0[f].notna())
                for cn, ctrl in (("size", ("Heavy.Atoms",)), ("size_nN", ("Heavy.Atoms", "n_basic_N"))):
                    b = hc.blocks_est(t0, "lowb", ctrl, min_n=15, min_levels=2, minor=5)
                    if len(b) == 0: continue
                    s = hc.summarize(b)
                    if not s: continue
                    s.update(arm=arm, group=grp, cohort=coh, feature=f, thr=thr, ctrl=cn, kind="below_vs_above")
                    d = re_dz(blocks_dz(t0, "lowb", ctrl))
                    if d: s.update(d)
                    rows.append(s)
                # slope among lipids >= thr
                t1 = t0[t0[f] >= thr]
                for cn, ctrl in (("size_nN", ("Heavy.Atoms", "n_basic_N")),):
                    b = hc.blocks_est(t1, f, ctrl, min_n=15, min_levels=5)
                    if len(b) == 0: continue
                    s = hc.summarize(b)
                    if s: s.update(arm=arm, group=grp, cohort=coh, feature=f, thr=thr, ctrl=cn, kind="slope_among_above"); rows.append(s)
R = pd.DataFrame(rows); R.to_csv(os.path.join(hc.RES, "h14_threshold.csv"), index=False)
pd.set_option("display.width", 250)
x = R[(R.arm == "vitro") & (R.cohort == "all") & (R.ctrl == "size_nN")]
print(x[["feature", "kind", "thr", "mu", "k", "pos", "neg", "n_blocks", "p", "dz", "dz_lo", "dz_hi", "dz_n1"]].round(3).to_string())
