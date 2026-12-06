# Data dictionary

Two tables with the same 84 columns: `data_vitro.csv` (52,543 rows, 70 experiments) and `data_vivo.csv` (6,375 rows, 50 experiments). One row is one ionizable lipid in one formulation in one experiment. Blank means "not stated". An explicit `0` means "assessed, negative". Read every file as strings (`dtype=str, keep_default_na=False`) if you need to tell the two apart.

Keys. `LNP_ID` identifies a row. `Index` is an upstream label that repeats (it is not a key). `Experiment_ID` has the form `INITIALS_YEAR` (`AA_2008`) and is the unit to split on; `Publication_PMID` identifies the paper and `lab` the laboratory group. `IL_name` is not a structure key: join and de-duplicate on `IL_SMILES`.

## Columns carried over from LNPDB (66)

| group | columns |
|---|---|
| identity | `Index`, `LNP_ID`, `Experiment_ID`, `Formulation_ID` |
| ionizable lipid (IL) | `IL_name`, `IL_SMILES`, `IL_protonated_SMILES`, `IL_head_*`, `IL_linker_*`, `IL_tail1-4_*` (name and SMILES each) |
| composition | `IL_molratio`, `HL_*`, `CHL_*`, `PEG_*`, `fifthcomponent_*` (name, SMILES, molar ratio), `IL_to_nucleicacid_massratio`, `IL_to_nucleicacid_chargeratio` |
| preparation | `Aqueous_buffer`, `Dialysis_buffer`, `Mixing_method` |
| biology and readout | `Model`, `Model_type`, `Model_target`, `Route_of_administration`, `Cargo`, `Cargo_type`, `Dose_ug_nucleicacid`, `Experiment_method`, `Experiment_batching`, `Experiment_value` |
| publication | `Publication_link`, `Publication_PMID` |
| RDKit descriptors of `IL_SMILES` | `Heavy.Atoms`, `Rings`, `Aromatic.Rings`, `Rotatable.Bonds`, `ExactMolWt`, `Topological.Polar.Surface.Area`, `Hydrogen.Bond.Donors`, `Hydrogen.Bond.Acceptors`, `LogP`, `Molar.Refractivity`, `Fraction.sp3.Carbons`, `sp3.Carbons`, `Nitrogen.Count`, `Molecular.Weight`, `has_ester`, `has_carbonate`, `has_disulfide` |

Notes on specific columns:

- `IL_head_*`, `IL_linker_*`, `IL_tail1-4_*` are the reaction building blocks of the lipid, each listed once per distinct component. They are not the attachment points of the final molecule.
- `IL_protonated_SMILES` is one mono-protonated microstate (the proton on one chosen basic site).
- `IL_to_nucleicacid_massratio` is the ionizable-lipid to nucleic-acid mass ratio only.
- `PEG_SMILES` for polydisperse PEG-lipids is a nominal 45-ethylene-oxide representative, not a measured molecule.
- `ExactMolWt` is LNPDB's `van.der.Waals.Molecular.Volume`, renamed: its values equal the exact molecular weight of `IL_SMILES`, never a volume.
- `Experiment_value` is the population z-score of the log10 readout within the experiment. Where the source reports a discretised readout it is the bin ordinal. Values from different experiments are not poolable.
- Descriptors are computed with RDKit 2025.09.6; descriptors and canonical SMILES depend on the version.

## Columns added here (18)

| column | meaning |
|---|---|
| `Publication_DOI` | DOI of the paper, checked against the PMID record |
| `aqueous_organic_ratio` | aqueous-to-organic volume ratio of the mixing step, where stated |
| `source_phase` | the source's own `phase` field, verbatim (`phase_1` to `phase_4`); filled only for `AC_2025` |
| `Num_carbon_in_tail`, `num_protonatable_nitrogens`, `num_permanent_cationic_N`, `formal_net_charge`, `num_unsaturated_cc_bonds` | further RDKit-derived counts for `IL_SMILES` |
| `Experiment_value_within_model` | z-score within the normalization block and `Model_type` (in vivo: and `Model_target`); blank where the sub-block has fewer than 6 rows |
| `value_normalization_unit` | the block `Experiment_value` was standardized in: `experiment` (default), `source_file`, `experiment_x_model_type`, `experiment_x_model_target` |
| `confidence` | `high`, `medium` or `low`: confidence in the stored structure |
| `positional_ambiguity` | `1` where which atom bears which substituent is a convention, not a measurement |
| `structure_assumed` | `1` where a specific structural feature was assumed; `curation_note` says which |
| `value_is_bound` | `upper` (value on the floor of a heat-map colour scale) or `lower` (censored past an axis limit); the stored number is then a representative, not a measurement |
| `value_basis_caveat` | the value measures the right quantity but its basis has a stated reservation. Tokens: `assumed_source_scale`, `impure_material`, `unanchored_pooled_block`, `unpublished_in_cited_source`, `unresolved_measurement_provenance`; details are in `curation_note` |
| `design_axis` | what varies within one lipid in the experiment: `chemistry`, `formulation` or `mixed` |
| `lab` | the laboratory group |
| `curation_note` | free text on how the row was read from its paper |

## `curation_notes.csv`

When a statement applies to every row of one experiment arm it is stored once here (`note_id`, `experiment_note`), and the rows carry `[see curation_notes.csv <note_id>]`. To restore the whole note:

```python
import pandas as pd
notes = pd.read_csv("data/curation_notes.csv").set_index("note_id")["experiment_note"]
df = pd.read_csv("data/data_vitro.csv", low_memory=False)
df["curation_note"] = df["curation_note"].fillna("").str.replace(
    r"\[see curation_notes\.csv ([^\]]+)\]", lambda m: notes[m.group(1)], regex=True)
```

## `Original_LNPDB.csv`

The LNPDB export this work started from (19,797 rows, 66 columns) with one column renamed (`ExactMolWt`, above). Provided so the comparison with upstream can be re-run.
