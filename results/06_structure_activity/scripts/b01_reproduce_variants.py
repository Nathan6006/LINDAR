"""B01: independent reproduction of a01 + all sensitivities (size-adj x3, audit-clean, caveat-dropped, chemistry-only),
LOLO, lab-split discovery/validation.  Outputs (results/):
 b01_variants.csv        arm,variant,feature + pooled stats
 b01_lab_level.csv.gz    arm,variant,feature,lab,z,W,nb  (lab-level z used by everything downstream)
 b01_block_level_raw.csv.gz  raw block-level rhos (for cell-class / family analyses reuse)
 b01_lolo.csv, b01_labsplit.csv, b01_labsplit_overall.csv, b01_repro_check.csv
Run: python3 -I results/06_structure_activity/scripts/b01_reproduce_variants.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, p3lib, b_common as bc

feats = bc.feat_names()
VARS = ["raw", "adj_heavy", "adj_mass", "adj_ntails", "audit", "caveat", "chem"]
CTRL = {"adj_heavy": "Heavy.Atoms", "adj_mass": "ExactMolWt", "adj_ntails": "n_tails"}
allsum, alllab, lolos, splits, overall, blockraw = [], [], [], [], [], []
for arm in ("vitro", "vivo"):
    d = p3lib.load(arm)
    cache = {}
    for v in VARS:
        rows = bc.variant_rows(d, v)
        key = "all" if v in ("raw", "adj_heavy", "adj_mass", "adj_ntails") else v
        if key not in cache: cache[key] = bc.lipid_tab(rows)
        lt = cache[key]
        bt = bc.block_table(lt, feats, ctrl=CTRL.get(v))
        s, ll = bc.summarize(bt)
        s["arm"] = arm; s["variant"] = v; ll["arm"] = arm; ll["variant"] = v
        allsum.append(s); alllab.append(ll)
        if v == "raw":
            b = bt.copy(); b["arm"] = arm; blockraw.append(b)
        if v in ("raw", "adj_heavy"):
            lo = bc.lolo(ll); lo["arm"] = arm; lo["variant"] = v; lolos.append(lo)
            sp, ov = bc.lab_split(ll, nsplit=1000, seed=11)
            sp["arm"] = arm; sp["variant"] = v; splits.append(sp)
            ov.update(arm=arm, variant=v); overall.append(ov)
        print(arm, v, "lipid-blocks", lt.block.nunique(), "features", len(s), "labs(max)", s.n_labs.max() if len(s) else 0, flush=True)
V = pd.concat(allsum); V.to_csv(os.path.join(bc.OUT, "b01_variants.csv"), index=False)
pd.concat(alllab).to_csv(os.path.join(bc.OUT, "b01_lab_level.csv.gz"), index=False, compression="gzip")
pd.concat(blockraw).to_csv(os.path.join(bc.OUT, "b01_block_level_raw.csv.gz"), index=False, compression="gzip")
pd.concat(lolos).to_csv(os.path.join(bc.OUT, "b01_lolo.csv"), index=False)
pd.concat(splits).to_csv(os.path.join(bc.OUT, "b01_labsplit.csv"), index=False)
pd.DataFrame(overall).to_csv(os.path.join(bc.OUT, "b01_labsplit_overall.csv"), index=False)

# ---- reproduction check vs a01 (coordinator) -------------------------------------------------
a = pd.read_csv(os.path.join(bc.OUT, "a01_global_screen.csv"))
chk = []
for arm in ("vitro", "vivo"):
    for adj, v in (("raw", "raw"), ("size_adj", "adj_heavy")):
        x = a[(a.arm == arm) & (a.adj == adj)][["feature", "rho_pooled", "n_labs", "n_blocks", "labs_pos", "labs_neg", "p_re"]]
        y = V[(V.arm == arm) & (V.variant == v)][["feature", "rho", "n_labs", "n_blocks", "labs_pos", "labs_neg", "p"]]
        m = x.merge(y, on="feature", how="outer", suffixes=("_a01", "_b"), indicator=True)
        both = m[m._merge == "both"]
        chk.append(dict(arm=arm, adj=adj, n_a01=len(x), n_b=len(y), n_both=len(both), only_a01=int((m._merge == "left_only").sum()),
                        only_b=int((m._merge == "right_only").sum()),
                        max_abs_rho_diff=float((both.rho_pooled - both.rho).abs().max()),
                        n_labs_mismatch=int((both.n_labs_a01 != both.n_labs_b).sum()),
                        n_blocks_mismatch=int((both.n_blocks_a01 != both.n_blocks_b).sum()),
                        signcount_mismatch=int(((both.labs_pos_a01 != both.labs_pos_b) | (both.labs_neg_a01 != both.labs_neg_b)).sum()),
                        max_abs_logp_diff=float((np.log10(both.p_re.clip(lower=1e-300)) - np.log10(both.p.clip(lower=1e-300))).abs().max())))
        bad = both[(both.rho_pooled - both.rho).abs() > 1e-3]
        if len(bad): print("MISMATCH", arm, adj); print(bad.head(10).to_string())
pd.DataFrame(chk).to_csv(os.path.join(bc.OUT, "b01_repro_check.csv"), index=False)
pd.set_option("display.width", 250); print(pd.DataFrame(chk).to_string())
print(pd.DataFrame(overall).to_string())
