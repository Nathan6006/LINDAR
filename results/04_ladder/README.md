# 04 Split ladder

Out-of-sample performance of XGBoost and of reimplementations of two published recipes (LiON, AGILE) on five splits of
increasing separation: random, molecule, Butina 0.7 cluster, whole experiment, whole laboratory. Seven group-disjoint
folds per rung, seed 7.

```bash
python3 -I results/04_ladder/scripts/ladder7.py
python3 -I results/04_ladder/scripts/shuffled_lab_rho.py
python3 -I results/figures/scripts/fig3_ladder_build_cache.py    # writes the data table Table 1 reads
python3 -I results/04_ladder/scripts/table1_ladder.py
```

The scripts score the cached per-fold predictions in `results/shared/scores/` and the fold assignments in
`results/shared/inputs/folds7.npz`; nothing is refitted. Primary metrics are the pooled Spearman and the
within-experiment Spearman; `LADDER7_REPORT.md` says which one each table uses. Outputs: `ladder7_results.csv`,
`ladder7_paired.csv`, `ladder7_controls.csv`, `ladder7_per_experiment.csv`, `shuffled_lab_metrics.csv`, `table1_ladder.csv`
and `.xlsx`. Runtime: minutes.
