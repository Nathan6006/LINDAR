"""Rule 'Rotatable.Bonds >= 22' (top-10% outcome) scored directly (gap fill for the g01 rule grid).

g01_rules builds its rule grid from feature quantiles (method='higher'); on the current corpus the Rotatable.Bonds
quantile that used to be 22 is 21, so the grid has no row for the '< 22' constraint.  This scores the literal
Rotatable.Bonds >= 22 rule (its complement is the '< 22' zone) with the SAME code path as g01_rules.main:
Prep -> lab_arrays -> meta_all, variant 'all', outcome top10.
Validation: two rules that ARE on the grid (hydrophobic_C_nohet >= 25, Rotatable.Bonds >= 26) must reproduce the
file's lor_all, k_all, pos_all, neg_all (exit code 3 if they do not).

Reads outputs/cache/g01_rules_vitro.csv (run g01_rules.py first); writes outputs/cache/g03_rb22.csv.
Run: python3 -I results/06_structure_activity/scripts/g03_rb22_gapfill.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g01_rules as G
lipid_blocks = G.lipid_blocks
arm = "vitro"
lt = lipid_blocks(arm, "all"); u = lt.drop_duplicates("IL_SMILES")
want = [("Rotatable.Bonds", 22.0), ("Rotatable.Bonds", 26.0), ("hydrophobic_C_nohet", 25.0)]
rules = pd.DataFrame([(f, t, float((u[f].astype(float).values >= t).mean())) for f, t in want], columns=["feature", "t", "frac_pool"])
P = G.Prep(lt, rules); labs, Z, V, ex = G.lab_arrays(P); M = G.meta_all(Z["lor"], V["lor"])
j = [o[0] for o in G.OUTC].index("top10")
fileR = pd.read_csv(os.path.join(G.RES, "g01_rules_vitro.csv")); fileR = fileR[fileR.outcome == "top10"]
rows, ok = [], True
for r, (f, t) in enumerate(want):
    d = dict(feature=f, t=t, frac_pool=rules.frac_pool[r], lor_all=float(M["mu"][r, j]), k_all=int(M["k"][r, j]), pos_all=int(M["pos"][r, j]), neg_all=int(M["neg"][r, j]), p_all=float(M["p"][r, j]))
    fr = fileR[(fileR.feature == f) & (np.abs(fileR.t - t) < 1e-9)]
    if len(fr):
        fr = fr.iloc[0]; same = abs(fr.lor_all - d["lor_all"]) < 1e-9 and int(fr.k_all) == d["k_all"] and int(fr.pos_all) == d["pos_all"] and int(fr.neg_all) == d["neg_all"]
        d["on_grid_file_row_matches"] = bool(same); ok &= same
    else:
        d["on_grid_file_row_matches"] = "not on grid"
    rows.append(d)
o = pd.DataFrame(rows); o.to_csv(os.path.join(G.RES, "g03_rb22.csv"), index=False)
pd.set_option("display.width", 250); print(o.round(4).to_string(index=False)); print("validation ok:", ok)
sys.exit(0 if ok else 3)
