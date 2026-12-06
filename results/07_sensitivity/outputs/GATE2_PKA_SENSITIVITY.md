# Does basicity explain the generalization penalty?

Within-experiment Spearman of the XGBoost baseline against the target, recomputed on the frozen seed-7 predictions inside basicity strata. Nothing is retrained. Macro mean over experiments, 95% bootstrap over laboratories (1000 draws), an experiment admitted at 8 or more rows in the stratum.

## pKa coverage

- unique ionizable lipids in the scored corpus: 20,743
- of those, with a MolGpKa prediction: 20,376
- rows covered: 52,176 of 52,543 (99.3%)

Rows without a prediction are dropped from this analysis and from nothing else. Coverage is not uniform across chemistry, so these strata are a sensitivity check and not a replacement for the ladder.

## A. Within predicted-pKa bins

If the ladder were ranking lipids by basicity, restricting to one pKa band would remove most of the signal and most of the fall. The levels and the paired fall from the random rung are both reported.

| pKa bin | rung | n exp | n labs | rows | rho [95%] |
|---|---|---|---|---|---|
| < 6 | random | 13 | 6 | 12,662 | 0.254 [0.080, 0.541] |
| < 6 | exact molecule | 13 | 6 | 12,662 | 0.292 [0.080, 0.635] |
| < 6 | Butina 0.7 | 13 | 6 | 12,662 | 0.190 [-0.002, 0.496] |
| < 6 | whole experiment | 13 | 6 | 12,662 | 0.110 [0.014, 0.315] |
| < 6 | whole laboratory | 13 | 6 | 12,662 | 0.017 [-0.153, 0.276] |
| 6 to 7 | random | 17 | 8 | 1,449 | 0.403 [0.202, 0.791] |
| 6 to 7 | exact molecule | 17 | 8 | 1,449 | 0.351 [0.164, 0.704] |
| 6 to 7 | Butina 0.7 | 17 | 8 | 1,449 | 0.244 [0.068, 0.544] |
| 6 to 7 | whole experiment | 17 | 8 | 1,449 | 0.050 [-0.107, 0.264] |
| 6 to 7 | whole laboratory | 17 | 8 | 1,449 | -0.025 [-0.216, 0.183] |
| 7 to 8 | random | 25 | 9 | 2,184 | 0.318 [0.102, 0.729] |
| 7 to 8 | exact molecule | 25 | 9 | 2,184 | 0.352 [0.153, 0.740] |
| 7 to 8 | Butina 0.7 | 25 | 9 | 2,184 | 0.271 [0.111, 0.558] |
| 7 to 8 | whole experiment | 25 | 9 | 2,184 | 0.104 [-0.004, 0.261] |
| 7 to 8 | whole laboratory | 25 | 9 | 2,184 | -0.044 [-0.218, 0.127] |
| 8 to 9 | random | 51 | 22 | 9,147 | 0.451 [0.249, 0.825] |
| 8 to 9 | exact molecule | 51 | 22 | 9,147 | 0.420 [0.219, 0.774] |
| 8 to 9 | Butina 0.7 | 51 | 22 | 9,147 | 0.343 [0.175, 0.639] |
| 8 to 9 | whole experiment | 51 | 22 | 9,147 | 0.135 [0.041, 0.284] |
| 8 to 9 | whole laboratory | 51 | 22 | 9,147 | 0.159 [0.055, 0.320] |
| >= 9 | random | 64 | 25 | 26,672 | 0.464 [0.256, 0.815] |
| >= 9 | exact molecule | 64 | 25 | 26,672 | 0.426 [0.237, 0.748] |
| >= 9 | Butina 0.7 | 64 | 25 | 26,672 | 0.338 [0.181, 0.605] |
| >= 9 | whole experiment | 64 | 25 | 26,672 | 0.227 [0.103, 0.428] |
| >= 9 | whole laboratory | 64 | 25 | 26,672 | 0.232 [0.120, 0.418] |

| pKa bin | rung | drop from random | 95% | excludes 0 | n exp |
|---|---|---|---|---|---|
| < 6 | exact molecule | -0.038 | [-0.130, +0.037] | no | 13 |
| < 6 | Butina 0.7 | +0.064 | [-0.059, +0.232] | no | 13 |
| < 6 | whole experiment | +0.144 | [-0.041, +0.413] | no | 13 |
| < 6 | whole laboratory | +0.237 | [+0.033, +0.552] | yes | 13 |
| 6 to 7 | exact molecule | +0.051 | [-0.002, +0.132] | no | 17 |
| 6 to 7 | Butina 0.7 | +0.158 | [+0.046, +0.368] | yes | 17 |
| 6 to 7 | whole experiment | +0.353 | [+0.158, +0.734] | yes | 17 |
| 6 to 7 | whole laboratory | +0.428 | [+0.203, +0.855] | yes | 17 |
| 7 to 8 | exact molecule | -0.034 | [-0.102, +0.019] | no | 25 |
| 7 to 8 | Butina 0.7 | +0.047 | [-0.212, +0.307] | no | 25 |
| 7 to 8 | whole experiment | +0.213 | [+0.037, +0.510] | yes | 25 |
| 7 to 8 | whole laboratory | +0.361 | [+0.180, +0.694] | yes | 25 |
| 8 to 9 | exact molecule | +0.032 | [-0.031, +0.112] | no | 51 |
| 8 to 9 | Butina 0.7 | +0.108 | [+0.037, +0.229] | yes | 51 |
| 8 to 9 | whole experiment | +0.316 | [+0.144, +0.619] | yes | 51 |
| 8 to 9 | whole laboratory | +0.292 | [+0.134, +0.568] | yes | 51 |
| >= 9 | exact molecule | +0.039 | [-0.008, +0.100] | no | 64 |
| >= 9 | Butina 0.7 | +0.127 | [+0.050, +0.242] | yes | 64 |
| >= 9 | whole experiment | +0.237 | [+0.113, +0.442] | yes | 64 |
| >= 9 | whole laboratory | +0.233 | [+0.104, +0.444] | yes | 64 |

## B. By distance to the nearest training pKa

For every held-out row, the smallest absolute difference between its predicted pKa and the predicted pKa of any lipid in that fold's training set. A basicity-coverage explanation of the penalty predicts that the fall concentrates in the rows whose basicity is far from anything the model trained on.

| pKa gap | rung | n exp | n labs | rows | rho [95%] |
|---|---|---|---|---|---|
| < 0.05 | random | 70 | 27 | 52,174 | 0.498 [0.288, 0.839] |
| < 0.05 | exact molecule | 70 | 27 | 52,174 | 0.459 [0.261, 0.783] |
| < 0.05 | Butina 0.7 | 70 | 27 | 49,243 | 0.372 [0.208, 0.638] |
| 0.05 to 0.25 | Butina 0.7 | 2 | 2 | 2,925 | -0.033 [-0.550, 0.485] |
| < 0.05 | whole experiment | 69 | 27 | 47,549 | 0.226 [0.122, 0.397] |
| 0.05 to 0.25 | whole experiment | 7 | 5 | 4,545 | -0.005 [-0.159, 0.140] |
| 0.25 to 0.5 | whole experiment | 2 | 2 | 23 | 0.585 [0.486, 0.683] |
| 0.5 to 1 | whole experiment | 2 | 2 | 40 | -0.034 [-0.318, 0.250] |
| < 0.05 | whole laboratory | 69 | 27 | 50,378 | 0.210 [0.113, 0.368] |
| 0.05 to 0.25 | whole laboratory | 8 | 5 | 1,662 | 0.229 [0.016, 0.523] |
| 0.25 to 0.5 | whole laboratory | 3 | 2 | 93 | -0.062 [-0.326, 0.139] |
| 0.5 to 1 | whole laboratory | 2 | 2 | 40 | 0.440 [0.396, 0.483] |

Check B has little room to discriminate, and that is itself the answer. The share of each rung's scored rows whose nearest training pKa is within 0.05 units is printed below; predicted pKa is a continuous quantity over roughly seventeen thousand distinct lipids, so even a whole-laboratory hold-out leaves almost every held-out basicity represented in training. A basicity-coverage explanation of the penalty therefore has almost no rows to act on.

- random: 100.0% of 52,176 covered rows within 0.05 pKa units of a training lipid; median gap 0.0000
- exact molecule: 100.0% of 52,176 covered rows within 0.05 pKa units of a training lipid; median gap 0.0001
- Butina 0.7: 94.4% of 52,176 covered rows within 0.05 pKa units of a training lipid; median gap 0.0001
- whole experiment: 91.1% of 52,176 covered rows within 0.05 pKa units of a training lipid; median gap 0.0001
- whole laboratory: 96.6% of 52,176 covered rows within 0.05 pKa units of a training lipid; median gap 0.0001

| pKa gap | rung | drop from random | 95% | excludes 0 | n exp |
|---|---|---|---|---|---|
| < 0.05 | exact molecule | +0.039 | [-0.002, +0.101] | no | 70 |
| < 0.05 | Butina 0.7 | +0.126 | [+0.060, +0.229] | yes | 70 |
| < 0.05 | whole experiment | +0.274 | [+0.141, +0.485] | yes | 69 |
| < 0.05 | whole laboratory | +0.291 | [+0.135, +0.524] | yes | 69 |

## Files

- `results/gate2_pka_sensitivity.csv` every stratum level with its interval and denominators
- `results/gate2_pka_drops.csv` the paired fall from the random rung inside each stratum

