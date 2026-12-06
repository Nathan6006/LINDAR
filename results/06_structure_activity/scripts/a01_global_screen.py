"""A01: lab-aggregated within-block Spearman of each descriptor with Experiment_value, vitro and vivo,
raw and size-adjusted (partial on Heavy.Atoms). One estimate per block -> lab -> RE meta."""
import sys, os, json; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, p3lib, p3meta
ft = p3meta.feat_table()
feats = [c for c in p3meta.stored_cols() if c not in ("Heavy.Atoms",)] + [c for c in ft.columns if c != "IL_SMILES"]
feats = list(dict.fromkeys(feats))
out = {}
for arm in ("vitro", "vivo"):
    d = p3lib.load(arm)
    lt = p3meta.lipid_table(d)
    lt["heavy_ctrl"] = lt["Heavy.Atoms"].astype(float)
    raw = p3meta.screen(lt, feats); raw["adj"] = "raw"
    adj = p3meta.screen(lt, [f for f in feats if f not in ("heavy", "heavy_ctrl")], ctrl="heavy_ctrl"); adj["adj"] = "size_adj"
    r = pd.concat([raw, adj]); r["arm"] = arm
    r["q"] = r.groupby(["arm", "adj"])["p_re"].transform(lambda s: p3meta.bh(s.fillna(1)))
    out[arm] = r
res = pd.concat(out.values())
res.to_csv(os.path.join(p3lib.OUT, "a01_global_screen.csv"), index=False)
pd.set_option("display.width", 250)
for arm in ("vitro", "vivo"):
    for adj in ("raw", "size_adj"):
        s = res[(res.arm == arm) & (res.adj == adj)].sort_values("p_re")
        print(f"\n== {arm} {adj}  (features {len(s)})")
        print(s.head(18)[["feature", "rho_pooled", "n_labs", "n_blocks", "labs_pos", "labs_neg", "I2", "p_re", "q"]].round(4).to_string(index=False))
