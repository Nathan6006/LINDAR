"""D01: which formulation levers vary WITHIN (block x lipid)? how many labs/lipids/blocks support each?"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_common import *
import itertools, json
rows = []; cellrows = []
res = {}
for which in ("vitro", "vivo"):
    d = prep(which)
    g = d.groupby(["block", "lipid"], sort=False)
    # per cell: number of distinct levels per lever (NaN counted as its own level)
    nun = g[LEVERS].nunique(dropna=False)
    nun["lab"] = g.lab.first(); nun["exp"] = g.Experiment_ID.first(); nun["nrow"] = g.size()
    nun["axis"] = g.design_axis.agg(lambda s: s.mode().iloc[0])
    nun = nun.reset_index()
    nun["arm"] = which
    cellrows.append(nun)
cells = pd.concat(cellrows, ignore_index=True)
cells.to_csv(p3lib.OUT + "/d01_cells.csv.gz", index=False)
levs = LEVERS
out = []
for which in ("vitro", "vivo"):
    c = cells[cells.arm == which]
    for L in levs:
        v = c[c[L] >= 2]
        others = [x for x in levs if x != L]
        pure = v[(v[others] <= 1).all(axis=1)]
        out.append(dict(arm=which, lever=L, cells_varying=len(v), blocks=v.block.nunique(), exps=v.exp.nunique(),
                        labs=v.lab.nunique(), lipids=v.lipid.nunique(),
                        pure_cells=len(pure), pure_blocks=pure.block.nunique(), pure_labs=pure.lab.nunique(), pure_lipids=pure.lipid.nunique(),
                        labs_list=";".join(sorted(v.lab.unique())), pure_labs_list=";".join(sorted(pure.lab.unique()))))
inv = pd.DataFrame(out)
inv.to_csv(p3lib.OUT + "/d01_inventory.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(inv.drop(columns=["labs_list", "pure_labs_list"]).to_string())
# co-variation: for cells where L varies, which other levers also vary (fraction)
co = []
for which in ("vitro", "vivo"):
    c = cells[cells.arm == which]
    for L in levs:
        v = c[c[L] >= 2]
        if len(v) == 0: continue
        for M in levs:
            if M == L: continue
            fr = (v[M] >= 2).mean()
            if fr > 0: co.append(dict(arm=which, lever=L, with_lever=M, frac_cells_also_varying=round(fr, 3), n=len(v)))
pd.DataFrame(co).to_csv(p3lib.OUT + "/d01_covariation.csv", index=False)
# any variation in lipid x block: how many cells have >1 recipe tuple
for which in ("vitro", "vivo"):
    c = cells[cells.arm == which]
    anyv = (c[levs] >= 2).any(axis=1)
    print(which, "cells", len(c), "cells with any lever varying", int(anyv.sum()), "labs", c[anyv].lab.nunique(), "lipids", c[anyv].lipid.nunique())
