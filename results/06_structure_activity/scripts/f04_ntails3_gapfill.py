"""Rule 'n_tails >= 3' scored directly (gap fill for the f04e scan).

The f04e scan only scores thresholds that fall on decile quantiles of the feature; on the current corpus no decile lands
on n_tails == 3, so the scan has no row for that rule.  This scores the literal rule with the SAME code path as
f04e_scan.py (f_common.build, f04_rules.Geo.lab_stats, same evaluability rule NP>=10, same lift definitions).
Validation: the same procedure on n_tails >= 4 must equal the scan's own row (exit code 3 if it does not).  The
bootstrap CI uses a fresh seed-0 generator, so the CI (not the estimate or the lab counts) can differ from a scan row by
resampling noise.

Reads outputs/cache/f04e_vitro_all_scan.csv (run f04e_scan.py vitro all first); writes outputs/cache/f04_ntails3.csv.
Run: python3 -I results/06_structure_activity/scripts/f04_ntails3_gapfill.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_common as F, f04_rules as R
arm, cohort = "vitro", "all"
t = F.build(arm, cohort); G = R.Geo(t)
scan = pd.read_csv(os.path.join(F.RES, "f04e_vitro_all_scan.csv"))
out = []
for thr in (3.0, 4.0):
    x = t["n_tails"].astype(float).values; ok = np.isfinite(x); m = ((x >= thr) & ok)
    st = G.lab_stats(m.astype(np.float32)[:, None], adj=True)
    ev = st["NP"] >= 10; e = ev[:, 0]
    ll = np.log((st["O"] + .5) / (st["E"] + .5))[e, 0]; lla = np.log((st["O"] + .5) / (st["Eadj"] + .5))[e, 0]
    rng = np.random.default_rng(0); b = [rng.choice(lla, len(lla)).mean() for _ in range(1000)]
    pos = int((lla > 0).sum()); neg = int((lla < 0).sum())
    out.append(dict(rule=f"n_tails>={int(thr)}", coverage_rows=float(m.mean()), labs_ev=int(e.sum()), lift=float(np.exp(ll.mean())), lift_adj=float(np.exp(lla.mean())),
                    lo_adj=float(np.exp(np.percentile(b, 2.5))), hi_adj=float(np.exp(np.percentile(b, 97.5))), labs_gt1_adj=pos, labs_lt1_adj=neg,
                    p_sign=float(stats.binomtest(pos, pos + neg, .5).pvalue) if pos + neg else 1.0, coverage=float(st["NP"][e, 0].sum() / st["N"][e, 0].sum())))
o = pd.DataFrame(out); o.to_csv(os.path.join(F.RES, "f04_ntails3.csv"), index=False)
r4 = scan[(scan.feature == "n_tails") & (scan.op == ">=") & (scan.thr == 4.0)].iloc[0]
v = o[o.rule == "n_tails>=4"].iloc[0]
chk = dict(lift_adj=abs(v.lift_adj - r4.lift_adj) < 1e-9, labs_ev=int(v.labs_ev) == int(r4.labs_ev), labs_gt1=int(v.labs_gt1_adj) == int(r4.labs_gt1_adj), labs_lt1=int(v.labs_lt1_adj) == int(r4.labs_lt1_adj))
pd.set_option("display.width", 250); print(o.round(4).to_string(index=False)); print("validation vs scan row n_tails>=4:", chk)
sys.exit(0 if all(chk.values()) else 3)
