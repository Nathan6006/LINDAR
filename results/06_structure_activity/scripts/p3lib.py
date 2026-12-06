"""Shared library for the structure-activity ("design rules") analyses of results/06_structure_activity.

Reads the corpus (data/data_vitro.csv, data/data_vivo.csv) from the repository root, and offers: the row
table, the per-molecule feature table (stored descriptors + RDKit-derived structural features), and
block-level meta-analysis tools.  The repository root is found from this file's location; intermediate
tables are written to results/06_structure_activity/outputs/cache/ and small cached inputs are read from
results/06_structure_activity/inputs/.

Unit conventions (decided once, here):
  * BLOCK  = (Experiment_ID, Model_type) for in vitro; (Experiment_ID, Model_target or Model_type)
             for in vivo. Experiment_value is already a within-experiment z of log10 readout
             (population sd), unless value_normalization_unit says otherwise, so ranks
             are only comparable WITHIN a block.
  * A block contributes ONE estimate; blocks are grouped by `lab`; the aggregation unit is the
    LAB (each lab counts once).
  * Rows are NOT independent: one lipid can have many formulation rows in a block. Estimators
    collapse to per-(block, lipid) means unless a function says otherwise.
"""
import os, hashlib, functools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)                                  # results/06_structure_activity
ROOT = os.path.dirname(os.path.dirname(FOLDER))                 # repository root
INPUTS = os.path.join(FOLDER, "inputs")
OUT = os.path.join(FOLDER, "outputs", "cache")                  # re-creatable intermediate tables
os.makedirs(OUT, exist_ok=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def banner():
    return {w: md5(os.path.join(ROOT, f"data/data_{w}.csv")) for w in ("vitro", "vivo")}


NUMERIC = ["Experiment_value", "Experiment_value_within_model", "IL_molratio", "HL_molratio",
           "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio",
           "IL_to_nucleicacid_massratio", "IL_to_nucleicacid_chargeratio", "Dose_ug_nucleicacid",
           "Heavy.Atoms", "Rings", "Aromatic.Rings", "Rotatable.Bonds", "ExactMolWt",
           "Topological.Polar.Surface.Area", "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors",
           "LogP", "Molar.Refractivity", "Fraction.sp3.Carbons", "sp3.Carbons", "Nitrogen.Count",
           "Molecular.Weight", "has_ester", "has_carbonate", "has_disulfide",
           "aqueous_organic_ratio", "Num_carbon_in_tail", "num_protonatable_nitrogens",
           "num_permanent_cationic_N", "formal_net_charge", "num_unsaturated_cc_bonds"]


@functools.lru_cache(maxsize=None)
def load(which):
    d = pd.read_csv(os.path.join(ROOT, f"data/data_{which}.csv"), dtype=str,
                    keep_default_na=False, low_memory=False)
    for c in NUMERIC:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["arm"] = which
    mt = d["Model_type"].where(d["Model_type"] != "", "NA")
    if which == "vivo":
        tgt = d["Model_target"].where(d["Model_target"] != "", "NA")
        d["block"] = d["Experiment_ID"] + "|" + tgt + "|" + d["Route_of_administration"]
    else:
        d["block"] = d["Experiment_ID"] + "|" + mt
    d["caveat"] = (d["confidence"].isin(["low", "medium"]) | d["value_is_bound"].isin(["upper", "lower"])
                   | (d["value_basis_caveat"] != "") | (d["structure_assumed"] == "1")
                   | (d["positional_ambiguity"] == "1"))
    return d


def both():
    return pd.concat([load("vitro"), load("vivo")], ignore_index=True)


AUDIT_CSV = os.path.join(INPUTS, "audit_confirmed_errors.csv")


def flagged_experiments(kind="any"):
    """Experiment_IDs that carry >=1 audit-confirmed error (audit of 2026-11-24, inputs/audit_confirmed_errors.csv).
    kind='any': any confirmed error. kind='core': error touches structure/value/model columns
    (IL_*, SMILES, Experiment_value, Model*) -- the ones that can move a structure-activity estimate.
    Used ONLY for sensitivity analyses ('drop flagged experiments'); the primary estimate keeps them."""
    e = pd.read_csv(AUDIT_CSV)
    e = e[e.adv_verdict != "REFUTED"]
    if kind == "core":
        e = e[e.columns_affected.str.contains(r"IL_|SMILES|Experiment_value|Model|value", case=False, regex=True, na=False)]
    return sorted(set(e.experiment_id))


COVERAGE_CSV = os.path.join(INPUTS, "audit_coverage.csv")


def audited_clean_experiments(min_verified=0.90, max_wrong=0.02):
    """Experiments whose IL_structure AND value column groups are audit-VERIFIED for >= min_verified of rows
    and WRONG for <= max_wrong (row-level audit of 2026-11-24, inputs/audit_coverage.csv). A strict-subset sensitivity
    cohort: 'does the observation survive on experiments whose structures and values were independently
    re-derived from the paper?'. Primary estimates do NOT use it."""
    c = pd.read_csv(COVERAGE_CSV)
    c = c[c.column_group.isin(["IL_structure", "value"])].copy()
    c["fv"] = c.n_verified_correct / c.n_rows_in_data
    c["fw"] = c.n_verified_wrong / c.n_rows_in_data
    g = c.groupby("experiment_id").agg(fv=("fv", "min"), fw=("fw", "max"), k=("fv", "size"))
    return sorted(g[(g.k == 2) & (g.fv >= min_verified) & (g.fw <= max_wrong)].index)
