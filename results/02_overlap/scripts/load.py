"""Loads the released corpus (data/data_vitro.csv, data/data_vivo.csv) into an analysis table. Read-only.

`Experiment_value` is a per-experiment z of log10 of the source's own readout (population sd): comparable WITHIN an experiment, not across experiments.
`Index` is an upstream row label that repeats; never join on it. `curation_note` is kept as stored (pointers into data/curation_notes.csv are not expanded: no analysis here reads note text).
"""
import hashlib
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repository root
FROZEN = os.path.join(ROOT, "data")


def snapshot_md5(which="vitro"):
    """md5 of the file load() will read."""
    h = hashlib.md5()
    with open(os.path.join(FROZEN, f"data_{which}.csv"), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_banner(which="vitro"):
    return f"data/data_{which}.csv md5 {snapshot_md5(which)}"


CORE = [
    "Experiment_ID", "LNP_ID", "IL_name", "IL_SMILES", "Experiment_value",
    "Experiment_value_within_model", "value_normalization_unit",
    "Model_type", "Model_target", "Model", "Cargo", "Cargo_type",
    "Experiment_method", "design_axis", "lab", "Publication_PMID",
    "IL_molratio", "HL_name", "HL_molratio", "CHL_molratio",
    "PEG_name", "PEG_molratio",
    "IL_to_nucleicacid_massratio", "Dose_ug_nucleicacid",
    "confidence", "positional_ambiguity", "structure_assumed",
    "value_is_bound", "value_basis_caveat", "curation_note",
    "Num_carbon_in_tail", "num_protonatable_nitrogens",
    "num_permanent_cationic_N", "formal_net_charge", "num_unsaturated_cc_bonds",
    "ExactMolWt", "LogP", "Topological.Polar.Surface.Area",
    "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors", "Rotatable.Bonds",
    "Molecular.Weight", "Heavy.Atoms", "Aromatic.Rings",
    "Fraction.sp3.Carbons", "sp3.Carbons", "Nitrogen.Count",
    "has_ester", "has_carbonate", "has_disulfide",
]


def load(which="vitro", verbose=True):
    path = os.path.join(FROZEN, f"data_{which}.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    keep = [c for c in CORE if c in df.columns]
    missing = [c for c in CORE if c not in df.columns]
    out = df[keep].copy()
    for c in ("Experiment_value", "Experiment_value_within_model", "ExactMolWt",
              "LogP", "Topological.Polar.Surface.Area", "Molecular.Weight",
              "Fraction.sp3.Carbons", "IL_molratio", "HL_molratio",
              "CHL_molratio", "PEG_molratio", "IL_to_nucleicacid_massratio",
              "Dose_ug_nucleicacid"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("Num_carbon_in_tail", "num_protonatable_nitrogens",
              "num_permanent_cationic_N", "formal_net_charge",
              "num_unsaturated_cc_bonds", "Hydrogen.Bond.Donors",
              "Hydrogen.Bond.Acceptors", "Rotatable.Bonds", "Heavy.Atoms",
              "Aromatic.Rings", "sp3.Carbons", "Nitrogen.Count",
              "has_ester", "has_carbonate", "has_disulfide"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if verbose:
        print(f"[load] {snapshot_banner(which)}")
        print(f"[load] {which}: {out.shape[0]} rows x {out.shape[1]} cols, "
              f"{out['Experiment_ID'].nunique()} experiments")
        if missing:
            print(f"[load] columns absent from the corpus: {missing}")
    return out


def analysis_table(which="vitro", require_value=True, require_smiles=True,
                   drop_formulation_only=False, verbose=True):
    """The table every experiment in this workspace starts from.

    `drop_formulation_only` removes `design_axis == 'formulation'` screens, which hold
    chemistry fixed. Default False, because a learnability claim should be shown on the
    WHOLE corpus first and then on the chemistry-varying part; dropping rows up front
    is the sort of choice that makes a result look better for a reason the reader
    cannot see.
    """
    df = load(which, verbose=verbose)
    n0 = len(df)
    steps = []
    if require_smiles:
        df = df[df["IL_SMILES"].str.strip() != ""]
        steps.append(("has IL_SMILES", len(df)))
    if require_value:
        df = df[df["Experiment_value"].notna()]
        steps.append(("has Experiment_value", len(df)))
    if drop_formulation_only:
        df = df[df["design_axis"] != "formulation"]
        steps.append(("design_axis != formulation", len(df)))
    if verbose:
        print(f"[analysis_table] {which}: {n0} -> {len(df)} rows, "
              f"{df['Experiment_ID'].nunique()} experiments")
        for name, n in steps:
            print(f"    after {name:30s} {n}")
    return df.reset_index(drop=True)
