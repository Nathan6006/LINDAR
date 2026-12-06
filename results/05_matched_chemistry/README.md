# 05 Matched chemistry

Does the fall in performance on whole-experiment and whole-laboratory splits survive when the test set is
re-weighted to the chemistry the training set contains?

```bash
python3 -I results/05_matched_chemistry/scripts/matched_mse.py
MATCHED_CELL_MODE=whole MATCHED_SUFFIX=_whole python3 -I results/05_matched_chemistry/scripts/matched_mse.py
python3 -I results/05_matched_chemistry/scripts/matched_report.py
python3 -I results/05_matched_chemistry/scripts/within_hit_paired.py
```

Reads the ladder scores in `results/shared/scores/` and `results/04_ladder/outputs/`. The `_whole` run matches on whole
lipids and is the one the paper uses; the default run matches on the all-chemistry pool and writes the files without the
infix. Outputs: `matched_mse*_estimates.csv`, `*_residual_share.csv`, `*_by_split.csv`, `*_cells.csv`, `MATCHED_MSE_REPORT.md`,
`within_hit_paired_*.csv` and `.txt`. Runtime: minutes.
