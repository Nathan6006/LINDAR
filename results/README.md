# Results

Every number and figure in the paper, the script that produces it, and the file it is written to. Run everything from the
repository root with the environment in `environment/requirements.txt` (`python3 -I results/<folder>/scripts/<script>.py`).
Every script reads only `data/`, its own folder's `inputs/`, `results/shared/`, and the `outputs/` of an earlier results
folder, and writes only to its own `outputs/`.

Corpus: `data/data_vitro.csv` (52,543 rows) and `data/data_vivo.csv` (6,375 rows), 58,918 rows in all, 84 columns each.

| folder | what it covers |
|---|---|
| `00_corpus/` | corpus description, source table, comparison with upstream LNPDB |
| `01_provenance/` | recovering the source of a measurement from chemistry, formulation and context |
| `02_overlap/` | how much chemistry and context the sources share |
| `03_agreement/` | agreement between experiments against the replicate ceiling |
| `04_ladder/` | the five-rung split ladder (random, molecule, Butina 0.7, whole experiment, whole laboratory) |
| `05_matched_chemistry/` | separating chemical novelty from provenance by post-stratification |
| `06_structure_activity/` | which descriptor trends survive size and library controls |
| `07_sensitivity/` | robustness of the ladder: unit of analysis, weights, experiment size, pKa, features |
| `figures/` | Figures 1-4 and the supplementary figures |
| `shared/` | code, inputs and cached per-fold predictions used by 04, 05, 07 and the figures |

`sh results/run_all.sh` runs every step in dependency order. Each step can also be run alone. The long ones are
`01_provenance/scripts/classify.py` and `perm.py` (hours) and `06_structure_activity/scripts/run_part3.py` (about 3
CPU-hours; it has its own driver, see its README).

## Number to file to script

Paths are relative to `results/`.

**Corpus (2.1)**

| number | output | script |
|---|---|---|
| rows, columns, experiments, publications, laboratories, lipids, LNPs | `00_corpus/outputs/corpus.json` `size` | `00_corpus/scripts/corpus.py` |
| publications, measurements and lipids added to LNPDB | same, `vs_lnpdb` | same |
| laboratory shares, cell-line and cargo shares | same, `labs`, `cargo`, `in_vitro_HeLa_row_share` | same |
| Supplementary Table 1 (data sources) | `00_corpus/outputs/Supplementary_Table_1.xlsx` | `00_corpus/scripts/make_supp_table1.py` |

`new_measurements` counts rows belonging to publications the upstream release did not have; it is not live minus upstream
(39,121).

**Provenance recovery (2.2)**

| number | output | script |
|---|---|---|
| within/between-experiment Tanimoto, permutation P | `01_provenance/outputs/descriptive.json` | `descriptive.py` |
| balanced accuracy, every split and feature set | `classify_vitro.json`, `classify_vivo.json` | `classify.py <vitro\|vivo>` |
| permutation null | `perm_vitro.json`, `perm_vivo.json` | `perm.py <vitro\|vivo>` |
| share of errors in the same laboratory | `confusion.json` | `confusion.py` |
| shared-split classifier, extra controls | `extra_shared_split.json` | `extra.py` |
| Supplementary Table 2 (classifier) | `Supplementary_Table_2.xlsx` | `make_supp_tables.py` |

`prep.py` must run first (fingerprints and Butina clusters, cached in `outputs/cache/`). `classify.py` and `perm.py`
checkpoint per configuration and skip a configuration already present in their output file; delete the output file to
force a refit.

**Overlap (2.2, 2.4)** `02_overlap/outputs/a06_support*.{json,csv}` and `a42_overlap_composition.json`, from
`a06_support.py` and `a42_overlap_composition.py`.

**Agreement (2.3)** `03_agreement/outputs/agreement.json`, `pairs.csv`, `ivv_pairs.csv`, from `agreement.py`.

**Split ladder (2.4)**

| number | output | script |
|---|---|---|
| rho, hit percentile, capture, by arm and rung | `04_ladder/outputs/ladder7_results.csv` | `ladder7.py` |
| paired drops and drop differences | `ladder7_paired.csv` | same |
| scrambled-target controls | `ladder7_controls.csv` | same |
| shuffled-laboratory control | `shuffled_lab_metrics.csv` | `shuffled_lab_rho.py` |
| Table 1 | `table1_ladder.csv`, `.xlsx` | `table1_ladder.py` (after `figures/scripts/fig3_ladder_build_cache.py`) |

`ladder7.py` scores cached per-fold predictions in `shared/scores/`; it does not refit. The deep-learning arms (LiON, AGILE)
exist only as cached predictions: they were retrained on a cluster in separate environments (LiON with chemprop 1.7.0, AGILE with
PyTorch 2.0.1; see `environment/requirements.txt`), and retraining is not part of this repository.

**Matched chemistry (2.5)**

| number | output | script |
|---|---|---|
| penalties, levels and intervals, whole-lipid pool | `05_matched_chemistry/outputs/matched_mse_whole_estimates.csv` | `matched_mse.py` with `MATCHED_CELL_MODE=whole MATCHED_SUFFIX=_whole` |
| residual shares | `matched_mse_whole_residual_share.csv` | same |
| per-split penalties | `matched_mse_whole_by_split.csv` | same |
| identical-fingerprint subsets | `within_hit_paired_estimates.csv` | `within_hit_paired.py` |

The default run of `matched_mse.py` (all-chemistry pool) writes the files without the `_whole` infix. Quote the pool
wherever a residual share is quoted: it is 57% for the whole-lipid pool and 49% for the all-chemistry pool.

**Structure-activity (2.6)** `06_structure_activity/outputs/part3_numbers.csv` and `.md`, `part3_matrix.csv` and
`headlines.csv`, from `run_part3.py`; see that folder's README for the headline-to-file table.

**Sensitivity (07)** `07_sensitivity/outputs/GATE2_*.md` and the CSVs beside them, from the four `gate2_*.py` scripts.
`gate2_matched_diagnostics.py` reads the whole-lipid matched-chemistry files from `05_matched_chemistry/outputs/`.
`gate2_pka_sensitivity.py` reads predicted pKa from `shared/inputs/molgpka_pka_2026-12-06.csv`; coverage is partial and printed.

**Figures** scripts in `figures/scripts/`, output in `figures/outputs/`.

| figure | reads | script |
|---|---|---|
| 1 study design | `data/` (cached UMAP coordinates in `figures/outputs/cache/`) | `fig1_study_design.py` |
| 2 provenance | `01_provenance/outputs/` | `fig2_build_cache.py`, `fig2_pca_cache.py`, `fig2_provenance.py` |
| 3 ladder | `04_ladder/outputs/` | `fig3_ladder_build_cache.py`, `fig3_ladder.py` |
| 4 design rules | `06_structure_activity/outputs/` | `fig4_design_rules_cache.py`, `fig4_design_rules.py` |
| supplementary leave-one-laboratory-out, in vivo | `shared/scores/`, `04_ladder/outputs/` | `supp_lolo_cache.py`, `fig_supp_lolo.py`, `supp_vivo_cache.py`, `fig_supp_vivo.py` |

## Not reproducible from this repository

- Retraining the deep-learning arms (cached predictions are provided).
- The pKa predictions of the 22,208 lipids. MolGpKa was run once and its predictions are in `shared/inputs/molgpka_pka_2026-12-06.csv`; the
  descriptor model's code is `06_structure_activity/scripts/h5_04_qsar.py` (`--eval-only` retrains it and reproduces the cross-validation and held-out
  errors of Methods 4.7), but the per-lipid table that Part 3 reads, `06_structure_activity/inputs/h5_basicity_columns.csv.gz`, is shipped precomputed
  and checked by `pka_table_check.py`.
- Two Part 3 comparisons that need a third-party database that is not redistributed (listed in the Part 3 README).
- Comparisons against earlier versions of the corpus.
