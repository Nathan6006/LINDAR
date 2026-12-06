# 07 Sensitivity

Robustness of the ladder result, all computed on the cached score vectors with nothing refitted.

```bash
python3 -I results/07_sensitivity/scripts/gate2_matched_diagnostics.py   # needs the _whole run of 05
python3 -I results/07_sensitivity/scripts/gate2_sensitivity.py
python3 -I results/07_sensitivity/scripts/gate2_feature_ablation.py
python3 -I results/07_sensitivity/scripts/gate2_pka_sensitivity.py
```

| script | question | report |
|---|---|---|
| `gate2_matched_diagnostics.py` | overlap and weight diagnostics behind the matched-chemistry penalties | `GATE2_MATCHED_DIAGNOSTICS.md` |
| `gate2_sensitivity.py` | unit of evaluation, training weights, experiment-size cutoff, chemistry rungs | `GATE2_SENSITIVITY.md` |
| `gate2_feature_ablation.py` | formulation and biological-context ablations | `GATE2_FEATURE_ABLATION.md` |
| `gate2_pka_sensitivity.py` | whether predicted basicity explains the penalty (pKa coverage is partial and printed) | `GATE2_PKA_SENSITIVITY.md` |

Reads `results/shared/` and `results/04_ladder/outputs/`, `results/05_matched_chemistry/outputs/`. Runtime: minutes.

The pKa input is `shared/inputs/molgpka_pka_2026-12-06.csv`: MolGpKa over the full corpus (20,376 of 20,743 unique lipids, 99.3% of rows). An earlier table covered 17,426 lipids (93.2% of rows); every value it held is identical in this one, so the stratum counts and intervals differ only because 2,950 more lipids enter.
