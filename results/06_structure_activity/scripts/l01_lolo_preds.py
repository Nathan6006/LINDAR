"""L01: leave-one-lab-out per-lipid predictions (reuses stream F's table + engine, unchanged) so that stream L can compute
per-block ceilings and run library-design simulations.  Honest = every held-out lab is predicted by models trained on OTHER labs only
(F.train_mask also drops training rows with the identical IL_SMILES as any test lipid).
usage: python3 -I l01_lolo_preds.py ARM [COHORT]   -> outputs/cache/l01_lolo_preds_{arm}_{cohort}.csv.gz  (block, IL_SMILES, lab, exp, value, pct, pred_*)
Models: chem_rf, chemrec_rf, chem_ridge (F's untuned hyper-parameters), base_tail_total_C, base_LogP (sign learned on training labs).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, f_common as F
arm = sys.argv[1]; cohort = sys.argv[2] if len(sys.argv) > 2 else "all"
t = F.build(arm, cohort)
fs = F.feat_sets(t)
chem, rec = fs["chem"], fs["recipe"]
kinds = {"chem_rf": ("rf", chem), "chemrec_rf": ("rf", chem + rec), "chem_ridge": ("ridge", chem),
         "base_tail_total_C": ("base:tail_total_C", ["tail_total_C"]), "base_LogP": ("base:LogP", ["LogP"])}
res, preds = F.run_cv(t, kinds, fs, scheme="lolo", verbose=False, nproc=int(os.environ.get("P3_NPROC", "4")))
o = t[["block", "IL_SMILES", "lab", "exp", "value", "pct", "nrow"]].copy()
for k, v in preds.items(): o["pred_" + k] = v
o.to_csv(os.path.join(F.RES, f"l01_lolo_preds_{arm}_{cohort}.csv.gz"), index=False)
for k, b in res.items():
    s = F.summarize(b); print(arm, cohort, k, {a: round(s[a], 3) for a in ("n_labs", "n_blocks", "mean_lab_rho", "lab_boot_lo", "lab_boot_hi", "labs_pos")})
