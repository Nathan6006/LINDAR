"""Check the predicted-pKa table that Part 3 reads, against the numbers the paper states (Methods 4.7).

The table is `inputs/h5_basicity_columns.csv.gz`: one row per distinct ionizable lipid of the corpus,
keyed by exact `IL_SMILES`. The pKa of a lipid's strongest basic site is the median of two estimators,
MolGpKa (`molgpka_full_pka_max`; raw predictions in `results/shared/inputs/molgpka_pka_2026-12-06.csv`)
and the descriptor model of `h5_04_qsar.py` (`qsar_full_qsar_pka`). With two values the median is their mean;
with one value it is that value.

Asserts, each of which fails loudly:
  * the table covers every distinct IL_SMILES of data/data_vitro.csv and data/data_vivo.csv, and nothing else;
  * 22,135 lipids have a consensus and 73 have none (no estimator returned a value);
  * 300 lipids are covered by the descriptor model alone (MolGpKa skips hydrazines);
  * the consensus equals the median of the available estimators;
  * the MolGpKa column equals the raw MolGpKa file.
Writes outputs/pka_table_check.json. Exit code 0 on success.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FOLDER = os.path.abspath(os.path.join(HERE, ".."))

t = pd.read_csv(os.path.join(FOLDER, "inputs", "h5_basicity_columns.csv.gz"))
mg = pd.read_csv(os.path.join(ROOT, "results", "shared", "inputs", "molgpka_pka_2026-12-06.csv"))
lipids = set()
for arm in ("vitro", "vivo"):
    d = pd.read_csv(os.path.join(ROOT, "data", f"data_{arm}.csv"), usecols=["IL_SMILES"], dtype=str, keep_default_na=False)
    lipids |= set(d.IL_SMILES[d.IL_SMILES != ""])

out = {}
assert t.canonical.is_unique, "duplicate lipids in the pKa table"
assert set(t.canonical) == lipids, (len(set(t.canonical) - lipids), len(lipids - set(t.canonical)))
out["lipids"] = int(len(t))
cons = t.basicity_molecular_consensus
out["with_consensus"], out["without_consensus"] = int(cons.notna().sum()), int(cons.isna().sum())
assert (out["with_consensus"], out["without_consensus"]) == (22135, 73), out

m, q = t.molgpka_full_pka_max, t.qsar_full_qsar_pka
out["descriptor_model_only"] = int((m.isna() & q.notna()).sum())
assert out["descriptor_model_only"] == 300, out["descriptor_model_only"]
med = pd.concat([m, q], axis=1).median(axis=1)
out["max_abs_consensus_minus_median"] = float(np.nanmax(np.abs(cons - med)))
assert out["max_abs_consensus_minus_median"] < 1e-9 and (cons.isna() == med.isna()).all()

raw = mg[mg.status == "ok"].drop_duplicates("smiles").set_index("smiles").pka_max
j = t.set_index("canonical").molgpka_full_pka_max
out["molgpka_rows"] = int(j.notna().sum())
assert j.notna().sum() == len(raw) and np.allclose(j.dropna(), raw.reindex(j.dropna().index), atol=1e-9)

os.makedirs(os.path.join(FOLDER, "outputs"), exist_ok=True)
json.dump(out, open(os.path.join(FOLDER, "outputs", "pka_table_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0)
