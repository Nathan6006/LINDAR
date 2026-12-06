"""C03 library: turn pair lists (c01 generic, c02 named) into pair-in-block observations with within-pair deltas.

obs row = (arm, pair, block): the pair's two molecules both measured in the block.
  strict version: both molecules are cells of the SAME (block, recipe); delta = mean over shared recipes of
                  (value_E - value_L); dpct likewise on within-block percentiles.
  loose version : per-(block, molecule) mean over its recipes (any recipe).
Flags per obs: bound (either side a bound-censored cell), caveat (either side any caveat row), chem (all rows design_axis
chemistry), clean (experiment in audited-clean cohort), and tie (delta == 0).
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import p3lib, c_common

_CACHE = {}


def tables(arm):
    if arm in _CACHE: return _CACHE[arm]
    c = c_common.add_pct(c_common.cells(arm))
    l = c_common.loose(c)
    _CACHE[arm] = (c, l)
    return c, l


def build_obs(pairs, arm, clean_exps):
    """pairs: DataFrame[pid, molL, molE]. returns obs DataFrame with strict + loose deltas per (pid, block)."""
    c, l = tables(arm)
    P = pairs[["pid", "molL", "molE"]].drop_duplicates()
    # ---- loose
    lL = l[["block", "mol", "value", "pct", "any_bound", "any_caveat", "chem_axis", "lab", "exp", "model", "HL"]]
    x = P.merge(lL.add_suffix("_L").rename(columns={"mol_L": "molL"}), on="molL")
    x = x.merge(lL[["block", "mol", "value", "pct", "any_bound", "any_caveat", "chem_axis"]].add_suffix("_E")
                .rename(columns={"mol_E": "molE", "block_E": "block_L"}), on=["molE", "block_L"])
    x = x.rename(columns={"block_L": "block", "lab_L": "lab", "exp_L": "exp", "model_L": "model", "HL_L": "HL"})
    loose = pd.DataFrame(dict(pid=x.pid, molL=x.molL, molE=x.molE, block=x.block, lab=x.lab, exp=x.exp, model=x.model,
                              dz_loose=x.value_E - x.value_L, dp_loose=x.pct_E - x.pct_L,
                              bound_loose=x.any_bound_L | x.any_bound_E, cav_loose=x.any_caveat_L | x.any_caveat_E,
                              chem=x.chem_axis_L & x.chem_axis_E))
    # ---- strict
    cc = c[["block", "recipe", "mol", "value", "pct", "any_bound", "any_caveat", "chem_axis", "HL", "PEG"]]
    y = P.merge(cc.add_suffix("_L").rename(columns={"mol_L": "molL"}), on="molL")
    y = y.merge(cc[["block", "recipe", "mol", "value", "pct", "any_bound", "any_caveat"]].add_suffix("_E")
                .rename(columns={"mol_E": "molE", "block_E": "block_L", "recipe_E": "recipe_L"}), on=["molE", "block_L", "recipe_L"])
    y["dz"] = y.value_E - y.value_L; y["dp"] = y.pct_E - y.pct_L
    y["bnd"] = y.any_bound_L | y.any_bound_E; y["cav"] = y.any_caveat_L | y.any_caveat_E
    g = y.groupby(["pid", "block_L"], sort=False)
    strict = g.agg(dz_strict=("dz", "mean"), dp_strict=("dp", "mean"), n_recipes=("dz", "size"),
                   bound_strict=("bnd", "max"), cav_strict=("cav", "max"), HL=("HL_L", "first"),
                   hl_nuniq=("HL_L", "nunique")).reset_index().rename(columns={"block_L": "block"})
    o = loose.merge(strict, on=["pid", "block"], how="left")
    for cname in ("bound_strict", "cav_strict"):
        o[cname] = o[cname].astype("boolean").fillna(False).astype(bool)
    o["arm"] = arm
    o["clean"] = o.exp.isin(clean_exps)
    return o
