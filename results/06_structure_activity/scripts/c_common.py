"""Stream C shared helpers: flat molecule key, block definition, strict-recipe key, cell tables.

Decisions:
  * molecule identity for MMP = RDKit canonical SMILES WITHOUT stereo ('flat'); rows whose IL_SMILES differ only in
    stereo are merged into one molecule (counted in c00 output).
  * block = p3lib.load()['block'] for vitro (experiment|cell line). For vivo p3lib's block omits Model_type
    (merges mouse strains, e.g. AH_2026 APOEko + B6); stream C appends '|'+Model_type for vivo (same fix as stream E).
  * 'cell' = (block, strict recipe key, flat molecule); value = mean of its rows.
  * strict recipe key = HL_name, PEG_name, CHL_name, fifth component name, and the five mol-ratios, the two N/P-type ratios,
    dose, cargo, cargo type, aqueous/dialysis buffer, mixing method (numerics rounded to 1 dp).
  * 'loose' (same block, any recipe): one value per (block, molecule) = mean over its cells.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib

RECIPE_NUM = ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio",
              "IL_to_nucleicacid_massratio", "IL_to_nucleicacid_chargeratio", "Dose_ug_nucleicacid"]
RECIPE_STR = ["HL_name", "PEG_name", "CHL_name", "fifthcomponent_name", "Cargo", "Cargo_type", "Aqueous_buffer",
              "Dialysis_buffer", "Mixing_method"]
RES = p3lib.OUT


def flat(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


_flat_cache = {}
def flat_cached(smi):
    r = _flat_cache.get(smi)
    if r is None and smi not in _flat_cache:
        r = _flat_cache[smi] = flat(smi)
    return r


def rows(arm):
    d = p3lib.load(arm)
    d = d[d.IL_SMILES != ""].copy()
    if arm == "vivo":
        d["block"] = d["block"] + "|" + d["Model_type"].where(d["Model_type"] != "", "NA")
    d["mol"] = d.IL_SMILES.map(flat_cached)
    d = d[d.mol.notna()].copy()
    num = d[RECIPE_NUM].round(1).astype(str)
    d["recipe"] = (d[RECIPE_STR].astype(str).agg("|".join, axis=1) + "|" + num.agg("|".join, axis=1))
    d["bound"] = d.value_is_bound.isin(["upper", "lower"])
    d["chem_axis"] = d.design_axis == "chemistry"
    return d


def cells(arm):
    """one row per (block, recipe, mol). value = mean Experiment_value of its rows."""
    d = rows(arm)
    d = d[np.isfinite(d.Experiment_value)]
    g = d.groupby(["block", "recipe", "mol"], sort=False)
    c = g.agg(value=("Experiment_value", "mean"), nrow=("Experiment_value", "size"),
              vsd=("Experiment_value", "std"),
              lab=("lab", "first"), exp=("Experiment_ID", "first"), model=("Model_type", "first"),
              HL=("HL_name", "first"), PEG=("PEG_name", "first"),
              any_bound=("bound", "max"), all_bound=("bound", "min"), any_caveat=("caveat", "max"),
              chem_axis=("chem_axis", "min"), nform=("Formulation_ID", "nunique")).reset_index()
    c["arm"] = arm
    return c


def add_pct(c, mincell=8):
    """within-block percentile (mid-rank, 0..1) of each cell's value among ALL cells of its block (non-bound cells only
    define the reference distribution). strict-recipe percentile among cells of the same (block, recipe) is
    pct_rec when that recipe has >= mincell cells, else NaN."""
    c = c.copy()
    ref = c[~c.any_bound]
    def mid(v, ref_sorted):
        lo = np.searchsorted(ref_sorted, v, side="left"); hi = np.searchsorted(ref_sorted, v, side="right")
        return (lo + hi) / 2.0 / max(1, len(ref_sorted))
    c["pct"] = np.nan
    for b, idx in c.groupby("block").groups.items():
        rs = np.sort(ref.loc[ref.block == b, "value"].values)
        if len(rs): c.loc[idx, "pct"] = mid(c.loc[idx, "value"].values, rs)
    # (pct_rec removed: 20k recipe groups made it the run-time bottleneck and no analysis uses it)
    return c


def loose(c):
    """one value per (block, mol): mean over recipes; bound if any cell bound; pct = mean of cell pct."""
    g = c.groupby(["block", "mol"], sort=False)
    l = g.agg(value=("value", "mean"), pct=("pct", "mean"), lab=("lab", "first"), exp=("exp", "first"),
              model=("model", "first"), any_bound=("any_bound", "max"), any_caveat=("any_caveat", "max"),
              chem_axis=("chem_axis", "min"), ncell=("value", "size"), HL=("HL", "first")).reset_index()
    l["arm"] = c.arm.iloc[0]
    return l
