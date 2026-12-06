"""Source table for the descriptor matrix figure: one row per atlas descriptor (62), in vitro.

Columns: pooled within-block rho [CI], q, labs, I2 (b02 atlas); heavy-atom-adjusted rho, p, labs (same atlas, columns
rho_adj_heavy / p_adj_heavy / nlabs_adj_heavy; the atlas stores no CI for adjusted rows); within-series rho [CI], labs and
the like-for-like total (comp 'total_sub') at Butina count-ECFP4 similarity cutoffs 0.6 and 0.7
(b05all_within_between_family.py: all atlas descriptors).

Reads outputs/cache/b02_atlas_vitro.csv and b05all_within_between.csv; writes outputs/part3_matrix.csv.
Exit code 3 on a failed check.  Run: python3 -I results/06_structure_activity/scripts/part3_matrix.py
"""
import os, sys
import pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FOLDER = os.path.dirname(HERE)
R = os.path.join(FOLDER, "outputs", "cache")
A = pd.read_csv(os.path.join(R, "b02_atlas_vitro.csv")); B = pd.read_csv(os.path.join(R, "b05all_within_between.csv"))
if A.feature.nunique() != 62 or B[(B.arm == "vitro")].feature.nunique() != 62: print("expected 62 descriptors in atlas and b05all"); sys.exit(3)
out = A[["feature", "rho", "ci_lo", "ci_hi", "q", "n_labs", "labs_pos", "labs_neg", "I2", "rho_adj_heavy", "p_adj_heavy", "nlabs_adj_heavy", "status_final", "is_rep"]].copy()
out.columns = ["feature", "pooled_rho", "pooled_lo", "pooled_hi", "pooled_q", "pooled_labs", "pooled_pos", "pooled_neg", "pooled_I2", "adjheavy_rho", "adjheavy_p", "adjheavy_labs", "atlas_status", "is_rep"]
for g, nm in (("butina60", "b60"), ("butina70", "b70")):
    for comp, c in (("within", "w"), ("total_sub", "t")):
        s = B[(B.arm == "vitro") & (B.grouping == g) & (B.comp == comp)].set_index("feature")
        for col, new in (("rho", "rho"), ("ci_lo", "lo"), ("ci_hi", "hi"), ("p", "p"), ("n_labs", "labs"), ("labs_pos", "pos"), ("labs_neg", "neg")):
            out[f"{nm}_{c}_{new}"] = out.feature.map(s[col])
if out.b60_w_rho.notna().sum() < 55: print("too few within-series cells"); sys.exit(3)
out.to_csv(os.path.join(FOLDER, "outputs", "part3_matrix.csv"), index=False)
print(len(out), "rows; within-series cells b60", int(out.b60_w_rho.notna().sum()), "b70", int(out.b70_w_rho.notna().sum()))
