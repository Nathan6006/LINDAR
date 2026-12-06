"""F04e: all single-literal rules (feature >= / <= decile threshold; family size = #literals) scored on ALL labs (no fitting, so no selection
optimism beyond the BH-corrected family): lab-level geometric lift (top-quartile hit rate / expected), size-adjusted lift (Heavy.Atoms terciles
inside block), labs with lift>1, sign-test p, lab-bootstrap CI, BH q. usage: python3 -I f04e_scan.py ARM COHORT"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import f_common as F, f04_rules as R
arm, cohort = sys.argv[1:3]
t = F.build(arm, cohort); G = R.Geo(t)
feats = [f for f in R.RULE_FEATS if f in t.columns]
LIT, NAMES = R.make_literals(t, feats, ref=F.build(arm, 'all'))
st = G.lab_stats(LIT, adj=True)
ev = st["NP"] >= 10
ll = np.log((st["O"] + .5) / (st["E"] + .5)); lla = np.log((st["O"] + .5) / (st["Eadj"] + .5))
rng = np.random.default_rng(0); rows = []
for i, (f, d, th) in enumerate(NAMES):
    e = ev[:, i]
    if e.sum() < 4: continue
    x = ll[e, i]; xa = lla[e, i]
    b = [rng.choice(xa, len(xa)).mean() for _ in range(1000)]
    pos = int((xa > 0).sum()); neg = int((xa < 0).sum())
    rows.append(dict(arm=arm, cohort=cohort, feature=f, op=d, thr=th, labs_ev=int(e.sum()), lift=float(np.exp(x.mean())), lift_adj=float(np.exp(xa.mean())),
                     lo_adj=float(np.exp(np.percentile(b, 2.5))), hi_adj=float(np.exp(np.percentile(b, 97.5))), labs_gt1_adj=pos, labs_lt1_adj=neg,
                     p_sign=float(stats.binomtest(pos, pos + neg, .5).pvalue) if pos + neg else 1.0,
                     coverage=float(st["NP"][e, i].sum() / st["N"][e, i].sum())))
o = pd.DataFrame(rows)
import p3meta
o["q_sign"] = p3meta.bh(o.p_sign.values)
o["family_size"] = len(NAMES)
o.sort_values("lift_adj", ascending=False).to_csv(os.path.join(F.RES, f"f04e_{arm}_{cohort}_scan.csv"), index=False)
pd.set_option("display.width", 250)
print(len(NAMES), "literals;", len(o), "evaluable")
print(o.sort_values("lift_adj", ascending=False).head(15).round(3).to_string(index=False))
print(o.sort_values("lift_adj").head(10).round(3).to_string(index=False))
