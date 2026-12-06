"""Stream J shared helpers: item keys (what 'the same formulation' means across cell lines), cell-line classes,
within-experiment pair tables.  No scratchpad inputs.

ITEM: a cell-line-independent formulation unit inside an experiment.
  key_fid  : Formulation_ID (shared across cell lines in some experiments)
  key_rec  : flat IL_SMILES + HL/PEG/CHL/fifth names + 5 mol-ratios + 2 N/P ratios (1 dp) + cargo/cargo type/buffers/mixing,
             EXCLUDING dose (dose differs by cell line by design in JL_2026/WT_2026)
  key_il   : flat IL_SMILES only (lipid-level; mean over recipes in the block)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib

RES = p3lib.OUT
RECIPE_NUM = ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio",
              "IL_to_nucleicacid_massratio", "IL_to_nucleicacid_chargeratio"]
RECIPE_STR = ["HL_name", "PEG_name", "CHL_name", "fifthcomponent_name", "Cargo", "Cargo_type", "Aqueous_buffer",
              "Dialysis_buffer", "Mixing_method"]

_fc = {}
def flat(s):
    if s not in _fc:
        m = Chem.MolFromSmiles(s)
        _fc[s] = None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)
    return _fc[s]

# cell-line classes (own assignment; B's CELL_CLASS is the guide).  'cls' is coarse; 'ctype' finer.
CLASS = {
 "HeLa": "epithelial", "A549": "epithelial", "HEK293T": "epithelial", "HEK293": "epithelial",
 "IGROV1": "epithelial", "PC3": "epithelial", "4T1": "epithelial", "MC38": "epithelial",
 "B16F10": "epithelial", "HBE": "epithelial", "BEAS-2B": "epithelial", "BeWo_b30": "epithelial", "ARPE-19": "epithelial", "Neuro2a": "epithelial",
 "HepG2": "hepatic", "Huh7": "hepatic", "mouse_hepatocyte_primary": "hepatic",
 "DC2.4": "immune", "BMDC_mouse_primary": "immune", "Jurkat": "immune", "human_T_lymphocyte_primary": "immune", "human_CD8_T_lymphocyte_primary": "immune",
 "RAW264.7": "immune", "THP-1": "immune", "Ramos": "immune",
 "C2C12": "muscle_mesenchymal", "NIH-3T3": "muscle_mesenchymal", "mouse_chondrocyte_primary": "muscle_mesenchymal",
 "HUVEC": "endothelial", "INS-1E": "other",
}
def cls(m): return CLASS.get(m, "other")

def vitro_rows():
    d = p3lib.load("vitro")
    d = d[(d.IL_SMILES != "") & np.isfinite(d.Experiment_value)].copy()
    d["mol"] = d.IL_SMILES.map(flat)
    d = d[d.mol.notna()].copy()
    num = d[RECIPE_NUM].round(1).astype(str)
    d["key_rec"] = d.mol + "|" + d[RECIPE_STR].astype(str).agg("|".join, axis=1) + "|" + num.agg("|".join, axis=1)
    d["key_fid"] = d.Formulation_ID
    d["bound"] = d.value_is_bound.isin(["upper", "lower"])
    d["cls"] = d.Model_type.map(cls)
    return d
