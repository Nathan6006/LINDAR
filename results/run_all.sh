#!/bin/sh
# Re-runs every result from the corpus in `data/`, in dependency order. Run from the repository root:
#     sh results/run_all.sh
# Each step is also a single command you can run on its own (see results/README.md). Steps marked "long" take
# tens of minutes to hours on a laptop; the permutation null, the classifiers and Part 3 dominate.
set -e
cd "$(dirname "$0")/.."
PY="python3 -I"

# 00  corpus description and the supplementary table of data sources
$PY results/00_corpus/scripts/corpus.py
$PY results/00_corpus/scripts/make_supp_table1.py

# 01  provenance recovery (prep.py must run first: it builds the fingerprint and cluster caches)
$PY results/01_provenance/scripts/prep.py
$PY results/01_provenance/scripts/descriptive.py
$PY results/01_provenance/scripts/classify.py vitro        # long; checkpoints per configuration (delete the output to force a refit)
$PY results/01_provenance/scripts/classify.py vivo
$PY results/01_provenance/scripts/perm.py vitro            # long
$PY results/01_provenance/scripts/perm.py vivo
$PY results/01_provenance/scripts/confusion.py
$PY results/01_provenance/scripts/extra.py
$PY results/01_provenance/scripts/make_supp_tables.py

# 02  overlap of chemistry and context between sources
$PY results/02_overlap/scripts/a06_support.py
$PY results/02_overlap/scripts/a42_overlap_composition.py

# 03  agreement between experiments, noise reference points, in vitro versus in vivo
$PY results/03_agreement/scripts/agreement.py

# 04  split ladder (scores cached per fold in results/shared/scores; nothing is refitted)
$PY results/04_ladder/scripts/ladder7.py
$PY results/04_ladder/scripts/shuffled_lab_rho.py

# 05  matched chemistry
$PY results/05_matched_chemistry/scripts/matched_mse.py
MATCHED_CELL_MODE=whole MATCHED_SUFFIX=_whole $PY results/05_matched_chemistry/scripts/matched_mse.py
$PY results/05_matched_chemistry/scripts/matched_report.py
$PY results/05_matched_chemistry/scripts/within_hit_paired.py

# 07  sensitivity checks
$PY results/07_sensitivity/scripts/gate2_matched_diagnostics.py
$PY results/07_sensitivity/scripts/gate2_sensitivity.py
$PY results/07_sensitivity/scripts/gate2_feature_ablation.py
$PY results/07_sensitivity/scripts/gate2_pka_sensitivity.py

# figures that need the caches above, then Table 1
$PY results/figures/scripts/fig3_ladder_build_cache.py
$PY results/04_ladder/scripts/table1_ladder.py
$PY results/figures/scripts/supp_lolo_cache.py
$PY results/figures/scripts/supp_vivo_cache.py
$PY results/figures/scripts/fig2_build_cache.py
$PY results/figures/scripts/fig2_pca_cache.py

# 06  structure-activity (Part 3); see results/06_structure_activity/README.md for its options
$PY results/06_structure_activity/scripts/pka_table_check.py
$PY results/06_structure_activity/scripts/h5_04_qsar.py --eval-only
$PY results/06_structure_activity/scripts/run_part3.py --jobs 6    # long
$PY results/figures/scripts/fig4_design_rules_cache.py

# figures
$PY results/figures/scripts/fig1_study_design.py
$PY results/figures/scripts/fig2_provenance.py
$PY results/figures/scripts/fig3_ladder.py
$PY results/figures/scripts/fig4_design_rules.py
$PY results/figures/scripts/fig_supp_lolo.py
$PY results/figures/scripts/fig_supp_vivo.py
