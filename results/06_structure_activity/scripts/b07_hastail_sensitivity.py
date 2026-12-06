"""B07: atlas sensitivity excluding lipids with tail_total_C==0 (feature-artefact class: acyclic C-only segments <6 C or broken by S/O/ring).
raw + Heavy.Atoms-adjusted pooled rho on lt[tail_total_C>0].  Output outputs/cache/b07_hastail.csv.  Run: python3 -I results/06_structure_activity/scripts/b07_hastail_sensitivity.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, p3lib, b_common as bc
feats = bc.feat_names(); out = []
for arm in ("vitro", "vivo"):
    lt = bc.lipid_tab(p3lib.load(arm)); lt = lt[lt.tail_total_C > 0]
    for v, ctrl in (("hastail_raw", None), ("hastail_adj_heavy", "Heavy.Atoms")):
        s, _ = bc.summarize(bc.block_table(lt, feats, ctrl=ctrl)); s["arm"] = arm; s["variant"] = v; out.append(s)
pd.concat(out).to_csv(os.path.join(bc.OUT, "b07_hastail.csv"), index=False)
V = pd.read_csv(os.path.join(bc.OUT, "b01_variants.csv")); H = pd.concat(out)
m = V[V.variant == "raw"][["arm", "feature", "rho", "p", "n_labs"]].merge(H[H.variant == "hastail_raw"][["arm", "feature", "rho", "p", "n_labs"]], on=["arm", "feature"], suffixes=("", "_ht"))
pd.set_option("display.width", 200); print(m[m.feature.str.startswith(("tail", "n_tail", "head", "LogP", "Molar", "n_basic", "n_tertiary", "Num_carbon", "n_cc"))].round(3).to_string())
