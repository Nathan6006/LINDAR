"""F02: honest leave-one-lab-out (and leave-one-experiment-out) evaluation of within-block ranking models.
usage: python3 -I f02_lolo_models.py ARM SCHEME COHORT [models]   -> outputs/cache/f02_{arm}_{scheme}_{cohort}_blocks.csv.gz, _summary.csv
Target: within-block percentile of per-(block,lipid) mean Experiment_value. Metrics: per held-out block Spearman + top-decile enrichment,
aggregated per lab (n-weighted Fisher z), labs equal. Hyper-parameters fixed/untuned; ridge/enet alpha by inner lab-grouped CV on training labs."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, f_common as F

arm, scheme, cohort = sys.argv[1:4]
which = sys.argv[4].split(",") if len(sys.argv) > 4 else None
t = F.build(arm, cohort)
fs = F.feat_sets(t)
chem, rec, ctx = fs["chem"], fs["recipe"], fs["ctx"]
kinds = {}
for f in ["tail_total_C", "n_basic_N", "LogP", "Heavy.Atoms"]:
    kinds["base_" + f] = ("base:" + f, [f])
kinds["base_bestsingle"] = ("bestsingle", chem)
for k in ["ridge", "enet", "rf", "hgb", "pair"]:
    kinds[f"chem_{k}"] = (k, chem)
    kinds[f"chemrec_{k}"] = (k, chem + rec)
for k in ["rf", "hgb"]:
    kinds[f"chemrecctx_{k}"] = (k, chem + rec + ctx)
if which: kinds = {k: v for k, v in kinds.items() if k in which}
tag = f"f02_{arm}_{scheme}_{cohort}" + (("_" + sys.argv[5]) if len(sys.argv) > 5 else "")
t0 = time.time()
res, preds = F.run_cv(t, kinds, fs, scheme=scheme, verbose=True)
rows = []; allb = []
for name, b in res.items():
    s = F.summarize(b); s.update(model=name, arm=arm, scheme=scheme, cohort=cohort); rows.append(s)
    bb = b.copy(); bb["model"] = name; allb.append(bb)
pd.concat(allb).to_csv(os.path.join(F.RES, tag + "_blocks.csv.gz"), index=False)
sm = pd.DataFrame(rows)
sm.to_csv(os.path.join(F.RES, tag + "_summary.csv"), index=False)
json.dump({k: v for k, v in F.BEST.items()}, open(os.path.join(F.RES, tag + "_bestsingle.json"), "w"))
pd.set_option("display.width", 250)
print(sm[["model", "n_labs", "n_blocks", "mean_lab_rho", "lab_boot_lo", "lab_boot_hi", "re_rho", "I2", "labs_pos", "labs_neg", "mean_enr10"]].round(3).to_string(index=False))
print("seconds", time.time() - t0)
