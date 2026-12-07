# 06 Structure-activity: which descriptor trends survive size and library controls

Paper section 2.6.  A molecular descriptor is tested for a within-experiment association with the readout in every
experiment block, the block estimates are combined by laboratory (random effects, each laboratory counted once), and the
association is then re-tested after size control (Heavy.Atoms), on audit-clean experiments, with caveated rows dropped,
leave-one-laboratory-out, in lab-split discovery/validation, and within library families (Butina clusters on count ECFP4
at similarity cutoffs 0.6 and 0.7).  Around the descriptor atlas sit the matched-pair, formulation, vitro-to-vivo,
rule-scan, basicity, substructure, hierarchical-model, head-group and tail-architecture analyses; each script's docstring
says what it computes.  The letter in a module name (`b_common`, `e_common`, ...) is the analysis family it belongs to.

## Run

```bash
python3 -I results/06_structure_activity/scripts/run_part3.py --jobs 6      # from the repository root
python3 -I results/06_structure_activity/scripts/pka_table_check.py         # the predicted-pKa table against the corpus and the raw MolGpKa file
python3 -I results/06_structure_activity/scripts/h5_04_qsar.py --eval-only  # retrain the pKa descriptor model; cross-validation and held-out errors (about 1 min)
```

* Full chain: 75 steps, about 2.9 CPU-hours serially.  At 6 jobs on an idle 8-core machine, roughly 30-40 minutes
  wall (measured here under a machine load average of 250-450: 70 min wall for the last 72 steps, about 6 CPU-hours of summed step wall time).  The driver never runs more than 6 busy processes: every step is single-threaded
  (`OMP_NUM_THREADS=1` etc.) and the pools inside scripts are set to one worker (`P3_NPROC=1`).
* A full run starts from an empty `outputs/cache/` (everything recomputes).  `--resume` keeps finished steps
  (marker files in `outputs/cache/.done/`); `--only B01,C01` (or a stream letter) runs the steps those headlines need;
  `--only` writes `headlines.csv` and `headline_values.csv` for the selected headlines only; `--list` prints headlines, steps and estimated seconds; `--tables-only` rebuilds the tables from an existing cache.
* Exit code 0: every headline is `same` or `within_tolerance` of the expected values; 10: some headline differs;
  11: a step failed; 3: `data/` changed during the run.
* The driver only reads `data/` (md5 checked before and after) and this folder's `inputs/`; it writes only to `outputs/`.
  Step logs are in `outputs/cache/logs/`.

## What it produces

| file | content |
|---|---|
| `outputs/headlines.csv` | one row per headline (47): description, status vs expected values, live values, source file, the commands that produce it |
| `outputs/headline_values.csv` | one row per headline number: extractor spec, live value, expected value, difference, tolerance, status |
| `outputs/part3_numbers.csv`, `.md` | the live numbers grouped by topic (census, headline keys, size itself, lab-split, scorecard grades, morpholine-vs-basicity head swaps, atlas / matched-pair / contrast / rule evidence, ROBUST-bar checks, within-series estimates) |
| `outputs/part3_matrix.csv` | one row per atlas descriptor (62): pooled rho [CI], size-adjusted rho, within-series rho at Butina 0.6 and 0.7 (source table of the descriptor matrix) |
| `outputs/cache/` | every intermediate table (re-creatable; large) |

`inputs/expected_headline_values.csv` holds the values the headline table is checked against (the numbers obtained on
this corpus when the folder was ported).  The description text in `headlines.csv` carries the numbers first reported on an
earlier version of the corpus; the live numbers are the `values` column.

## Headline to output file

| headline | output file(s) in `outputs/cache/` | what it is |
|---|---|---|
| B01 | b02_atlas_vitro.csv | n_basic_N vitro rho +0.198 (11 labs) |
| B02 | b02_atlas_vitro.csv | tail_total_C vitro rho +0.198 reduces to size: +0.068 after Heavy.Atoms |
| B03 | b02_atlas_vitro.csv | LogP vitro rho +0.180, size-adjusted +0.029 (size family) |
| B04 | b02_atlas_vivo.csv | vivo tail_total_C +0.198 / LogP +0.205 / n_tail_arms6 +0.199, 0 REPLICATES |
| B05 | b01_labsplit_overall.csv | lab-split discovery/validation: 70% of vitro raw hits validate, 30% size-adjusted |
| C01 | c13_pooled.csv | morpholinyl head vs other small amine heads: -0.38 z (7/7 labs) |
| C02 | c13_pooled.csv | amide->ester -0.55 z (4 labs, 243 pairs) |
| C03 | c13_pooled.csv | tail-end length per added carbon NULL (-0.011 z/C, 11 labs) |
| C04 | c13_pooled.csv | per +2 C=C: vitro -0.41 z (7/7 labs) vs vivo +0.21 |
| C05 | c06_noise.json | replicate-difference noise SD 0.80 z vitro (0.80 pooled, vivo 1.20) |
| D01 | d04_meta.csv | PEG mol% vitro within-lipid slope -0.10 z per +1 mol% (7/8 labs neg, q 0.20), effect sits above ~3 mol% |
| D02 | d12_simpson.csv | Simpson inversion DOPE vs DSPC: pooled -0.52 (610 lipids) vs within-block +0.13 (5 labs) |
| D03 | d01_inventory.csv | recipe-lever inventory: cells that vary HL/PEG/CHL (HL_name 201 cells, 7 labs) |
| E01 | e01_a66_repro_summary.csv | A66: vitro->vivo rank transfer on shared formulations: 39 pairs / 10 pubs, median +0.151 |
| E02 | e05_gap_table.csv.gz | liver tail_total_C vivo +0.34 (7/7 labs) |
| E03 | e05_gap_table.csv.gz | EWG within 3 bonds of basic N: vivo +0.19 (8/8 labs) |
| E04 | e06_tropism_screen.csv | spleen-minus-liver selectivity: head_heavy +0.39 (5/5 labs), q_t 0.74 |
| E05 | e08_bounds.json | census: 558 of 1,960 vivo lipids appear in vitro anywhere |
| E06 | e09_strain_concordance.csv | ApoE-KO vs B6 (AH_2026): hepatocyte -0.35 z, lung epithelium -0.38 z |
| F01 | f02_vitro_lolo_all_summary.csv | vitro LOLO within-block Spearman: RF chem+recipe 0.267 (14/14 labs +) vs trivial tail_total_C 0.196 |
| F02 | f04e_vitro_all_scan.csv | rule n_N_with_methyl>=1: size-adjusted lift 1.23 (12/14 labs) |
| F03 | f04e_vitro_all_scan.csv | rule LogP >= 9.14 (decile threshold): size-adjusted lift 1.13, 14/14 labs |
| F04 | f04_ntails3.csv | rule n_tails >= 3: size-adjusted lift 1.17 (10/12 labs) |
| F05 | f04e_vitro_all_scan.csv | anti-rule: tail_total_C <= 16 has lift 0.48 raw (0.66 size-adjusted) |
| G01 | g01_rules_vitro.csv | soft constraint hydrophobic_C_nohet < 25: OR 3.6 for top-10% (12 labs 12/0) |
| G02 | g01_rules_vitro.csv | soft constraint LogP < 9.5: OR 4.0 top-10% (12 labs 12/0) |
| G03 | g03_rb22.csv | soft constraint Rotatable.Bonds < 22: OR 3.5 top-10% (9 labs 9/0) |
| G04 | g03_persistence.csv | G persistence: same molecule other cell line/target stays top-25% (+0.19 pooled |
| H01 | h04_screen.csv | strongest-site basicity (computed pK1) vitro +0.079 size+N-adjusted (14 labs) |
| H02 | h14_threshold.csv | low-pK1 penalty: lipids with computed pK1 < 7.5 are lower by ~ -0.46 z vs above (9 labs, size-adj) |
| I01 | i04_nn_cross_summary.csv, i04_summary.json | dark matter: median nearest-neighbour Tanimoto to another lab's lipid 0.64 |
| I02 | i06_summary.json | power: tau 0.30 z vitro / 0.54 vivo |
| J01 | j07_gs2025.csv, j08_insilico_summary.csv | GS_2025 dose series rank concordance 0.90-0.99 across 0.025-0.25 ug |
| L01 | l02b_ceiling_frac.csv | Spearman noise ceiling 0.74 [0.68,0.79] |
| L02 | l03b_improvement.csv | learned filter lifts library hit rate 1.37x at N=24 (9/13 labs) |
| L03 | l04_single.csv, l04_two_stage.csv | two-stage replicate plan lifts P(final pick in true top 10%) from 0.87 to 0.97 at B=96 (kappa 0.5) |
| M01 | m02_pca_summary.csv | AH_2026 shared potency PC1 = 70% (B6) / 90% (ApoE-KO) of target variance |
| M02 | m04_spleen_liver_feature_screen.csv | spleen-over-liver at fixed size rises with polar head: head_heavy +0.30 (4/4 labs, q 0.35) |
| N01 | n04_scorecard.csv | folk rule N06 '3-4 tails beat 2': vitro est +0.231 (11 labs), CONFIRMED after size+clean |
| N02 | n04_scorecard.csv | folk rule N20 'morpholine worse': vitro est -0.07 size-adjusted CONFIRMED but fragile in LOLO |
| N03 | n04_scorecard.csv | folk rule N17 'polyamine heads better': +0.14 CONFIRMED |
| O01 | o04_vitro_ranked.csv.gz | monosubstituted-phenyl (aromatic C-H) penalty: rank-biserial -0.245, 7/7 labs neg (M2 environment 3999906991, >=2) |
| O02 | o04_vitro_ranked.csv.gz | morpholine fragment penalty re-found blind: rank-biserial -0.20 (8/8 labs neg), absorbed jointly by hand covariates |
| P01 | p01_fits.csv | unified hierarchical model: only computed pK1 has CI excluding 0 (+0.098 z/pK |
| Q01 | q04_classpair_re.csv | NMe2 -> morpholine head swap: -0.40 z [-0.51,-0.29], 7 labs 0+/7- (matched pairs, scaffold-level) |
| R01 | r04d_contrasts.csv | 3-4 real tails vs 2 (size-adjusted rho): +0.142, 10/10 labs |
| R02 | r05_summary.csv | unsaturation: all classes -0.045 percentile (11 labs 4+/7-) |

The 47 headline numbers (184 keys) are in `outputs/headline_values.csv`; the source tables the headlines are read from are
committed in `outputs/cache/`; the rest of that folder (intermediates, logs) is re-created by the driver and not committed.  Headlines K01 and K02 of the original set of 49 are not part of this release (see below).

## Inputs that cannot be rebuilt from `data/`

| file | what it is | how it was produced |
|---|---|---|
| `inputs/audit_coverage.csv` | per experiment, rows verified correct / wrong against the source paper for the structure and value column groups | row-level audit of 2026-11-24; `p3lib.audited_clean_experiments()` selects experiments with >=90% verified and <=2% wrong rows (the "audit-clean" cohort) |
| `inputs/audit_confirmed_errors.csv` | experiment id, columns affected, verdict of every confirmed error of that audit (three columns) | same audit; `p3lib.flagged_experiments()` (used by p01 to drop flagged experiments) |
| `inputs/h5_basicity_columns.csv.gz` | predicted pKa of the strongest basic site of each of the 22,208 lipids, keyed by exact `IL_SMILES`, 14 columns | median of MolGpKa (`molgpka_full_pka_max`, raw predictions in `../shared/inputs/molgpka_pka_2026-12-06.csv`) and the descriptor model of `scripts/h5_04_qsar.py` (`qsar_full_qsar_pka`), built under RDKit 2025.9.6. 22,135 lipids have a value, 73 have none, and 300 hydrazine-containing lipids rest on the descriptor model alone (MolGpKa skips them). Shipped precomputed; `scripts/pka_table_check.py` checks it against the corpus and the raw MolGpKa file |
| `inputs/pka_training/combined_training_datasets_unique.sdf` | measured amine pKa compilation (Baltruschat and Czodrowski 2020), MIT licence in `LICENSE.md` | third-party; trains the additive pKa estimator in `h02_build_mol_table.py` and the descriptor model in `h5_04_qsar.py` |
| `inputs/pka_training/novartis_cleaned_mono_unique_notraindata.sdf`, `AvLiLuMoVe_cleaned_mono_unique_notraindata.sdf` | the two sets of the same compilation that the source marks as not in its training data | held out when `h5_04_qsar.py` is evaluated |
| `outputs/pka_model/` | written by `scripts/h5_04_qsar.py --eval-only`: `h5_04_qsar.json` (cross-validation and held-out errors of the descriptor model) and its predictions on the two held-out sets | `scripts/h5_01_chem.py` supplies the nitrogen classifier the model uses. Cross-validation uses 300 trees; the final model, which gives the held-out errors, uses 400. Predicting the lipids needs a lipid list and site table that are not shipped, so the full `h5_04_qsar.py` run is not reproducible here; the table it produced is `inputs/h5_basicity_columns.csv.gz` |
| `inputs/n_rules.md` | the table of literature folk rules scored by `n01`/`n04` | rule statements, sources and units, parsed by `n04_build_report.py` |

## Checks

* All 47 headline values (184 keys) are equal to `inputs/expected_headline_values.csv` (difference 0 on this corpus);
  `outputs/part3_matrix.csv` is byte-identical to the matrix of the run the expected values come from. The expected values
  were first computed with an earlier pKa table (21,218 lipids). Re-running with the 22,208-lipid table of this release
  leaves every headline and `part3_matrix.csv` unchanged, and changes only the tables that read predicted pKa (`h02`, `h04`,
  `h14`, `n_features`, `n01` to `n04`, `p01`, `u01` to `u03`, `v4_h3`, `v4_h4` in `outputs/cache/`). The changes that
  reach `outputs/part3_numbers.csv` are the morpholine-versus-basicity block (morpholine minus piperidine -0.317 z over 5
  laboratories, predicted -0.127 z, slope 0.153 z per pKa unit, mean pKa difference -0.83, five R2 values; the earlier table
  gave -0.424 z over 4 laboratories), two scorecard grade counts (UNSUPPORTED 16 to 17, WEAK_OPPOSITE 1 to 0), two lab-split
  shares (0.907 to 0.909, 0.724 to 0.741) and the q-value of the stream-U `n_morpholine` row (0.326 to 0.346). The
  low-pKa estimate quoted in the paper (-0.291 z over 12 laboratories at pKa < 7.5, size-controlled) is in
  `outputs/cache/h14_threshold.csv`, not in `part3_numbers.csv`. The other intermediate tables are identical or numerically equal (<=1e-9)
  to that run, except wall-clock `seconds` fields in three json summaries and the wording of the `source`, `unit` and
  `note` text columns of `n04_scorecard.csv`.
* `outputs/cache/` is about 55 MB and fully re-creatable; the rest of the folder is about 12 MB.
* `curation_note` text (the only column that differs between the corpus freeze the expected values were first computed on
  and the corpus in `data/`) is not read by any script here.

## Sensitivity check

Run in a copy of the repository with the largest vitro experiment (JL_2026, 11,696 rows) deleted from `data/data_vitro.csv`:
`run_part3.py --only D03,E05` reported both headlines `differs` (D03 `n_cells_HL` 154 vs 202; E05 `n_vitro_lipids` 20,735 vs 20,743),
so the comparison against the expected values can fail.

## Changes from the code that produced the paper numbers

* Paths only: scripts find the repository root from `__file__`; the feature table builder is `p3feat_v2.py` (it uses
  `p3lib.both()` for the lipid list; the lipid set is the same as with the loader it replaces).
* `v4_h3.py`, `h02`: precomputed basicity read from `inputs/h5_basicity_columns.csv.gz` (only the used columns of the table built for the paper).
* Pools inside scripts take their size from `P3_NPROC` (default as before) so the driver can cap parallelism; this does not
  change any result.
* Not shipped, because they need data that is not in this repository: the headlines K01 and K02 (the independent
  third-party-database comparison), and every comparison against corpus versions other than the one in `data/`
  (pre-repair columns, the attribution of feature fix versus corpus repair).
