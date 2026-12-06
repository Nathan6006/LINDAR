"""Column groups and one helper shared by the paired-assay functions (column names of data/data_*.csv)."""
import numpy as np
import pandas as pd

PREPARATION = ("Mixing_method", "Aqueous_buffer", "Dialysis_buffer", "aqueous_organic_ratio")

COMPOSITION = (
    ("", "IL_molratio"), ("HL_name", "HL_molratio"), ("CHL_name", "CHL_molratio"),
    ("PEG_name", "PEG_molratio"), ("fifthcomponent_name", "fifthcomponent_molratio"),
)

SMILES = "IL_SMILES"


def finite(series):
    x = pd.to_numeric(series, errors="coerce")
    return x.where(np.isfinite(x))
