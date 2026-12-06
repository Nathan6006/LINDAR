# Shared code, inputs and cached predictions

`code/` holds `lab.py` (row table, fold protocols, hit label and within-experiment metrics used by 04, 05, 07 and the figures; the model-fitting code it still contains is not run here) and `duet_metrics.py` (hit definitions and the hit-rate aggregation).
`inputs/` holds what the ladder scripts need and `data/` cannot cheaply regenerate: the fold assignments
(`folds7.npz`), the slim row table (`analysis_bundle.npz`), the unique-lipid table, predicted pKa (`molgpka_pka_2026-12-06.csv`,
MolGpKa, strongest basic site per lipid) and fold fractions. `scores/` holds one score vector per arm, rung and fold:
XGBoost (`xgboost/`, `xgboost_ablation/`, `xgboost_lolo/`), the reimplementations of two published recipes
(`published/`) and the in vivo ladder (`in_vivo/`). These are the predictions every ladder table is computed from.
