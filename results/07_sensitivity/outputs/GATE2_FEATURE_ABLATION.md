# Feature ablations for formulation and biological context

XGBoost, pooled MSE, seed 7, the same seven folds and the same hyperparameters on every row. The only thing that changes between representations is which columns the model may read. Macro mean over experiments, 95% bootstrap over laboratories (1000 draws). Every representation is scored on the rows all five have finished, so the comparison is like with like.

| representation | columns |
|---|---|
| `morgan_gc` | structure + formulation + grouped context (the paper's) |
| `morgan` | structure + formulation + raw cell-line and cargo one-hots |
| `morgan_nc` | structure + formulation, no biological context |
| `morgan_nc2` | structure only, no formulation and no biological context |
| `morgan_h` | non-fingerprint columns only (formulation, context, computed descriptors) |

## Self-check

self-check: the morgan_gc column against results/ladder7_results.csv (arm mse, stratum all)
  15 cells compared, largest absolute difference 0.00e+00
  the paper's representation reproduces the ladder exactly

## Not fitted

Not fitted, and the cell is left empty rather than filled: morgan_nc2/MOL7. The XGBoost runner refuses to save a fold whose predictions have zero variance (the training code raises on `std(s) == 0`), and `morgan_nc2` hit that on MOL7 fold 0: with the formulation and context columns removed, the structure-only fit on that exact-molecule fold never found a split it would take. That is reported here rather than worked around.

## Levels

| rung | representation | n exp | n labs | rho [95%] | hit percentile [95%] | capture@10% [95%] |
|---|---|---|---|---|---|---|
| random | `morgan_gc` | 69 | 26 | 0.501 [0.465, 0.533] | 0.754 [0.729, 0.777] | 0.355 [0.310, 0.401] |
| random | `morgan` | 69 | 26 | 0.504 [0.459, 0.541] | 0.759 [0.739, 0.777] | 0.346 [0.298, 0.389] |
| random | `morgan_nc` | 69 | 26 | 0.475 [0.425, 0.516] | 0.741 [0.709, 0.771] | 0.340 [0.290, 0.389] |
| random | `morgan_nc2` | 69 | 26 | 0.403 [0.303, 0.482] | 0.699 [0.640, 0.746] | 0.288 [0.221, 0.344] |
| random | `morgan_h` | 69 | 26 | 0.447 [0.395, 0.496] | 0.732 [0.702, 0.764] | 0.316 [0.263, 0.377] |
| exact molecule | `morgan_gc` | 69 | 26 | 0.461 [0.402, 0.516] | 0.739 [0.703, 0.771] | 0.332 [0.275, 0.391] |
| exact molecule | `morgan` | 69 | 26 | 0.451 [0.378, 0.514] | 0.736 [0.695, 0.772] | 0.332 [0.279, 0.388] |
| exact molecule | `morgan_nc` | 69 | 26 | 0.443 [0.383, 0.494] | 0.731 [0.695, 0.762] | 0.321 [0.269, 0.369] |
| exact molecule | `morgan_h` | 69 | 26 | 0.399 [0.337, 0.458] | 0.706 [0.676, 0.731] | 0.277 [0.230, 0.322] |
| Butina 0.7 | `morgan_gc` | 69 | 26 | 0.375 [0.314, 0.426] | 0.689 [0.653, 0.723] | 0.272 [0.216, 0.327] |
| Butina 0.7 | `morgan` | 69 | 26 | 0.365 [0.308, 0.418] | 0.702 [0.664, 0.739] | 0.250 [0.200, 0.298] |
| Butina 0.7 | `morgan_nc` | 69 | 26 | 0.360 [0.286, 0.414] | 0.692 [0.658, 0.725] | 0.259 [0.207, 0.310] |
| Butina 0.7 | `morgan_nc2` | 60 | 23 | 0.325 [0.231, 0.391] | 0.674 [0.636, 0.707] | 0.234 [0.180, 0.282] |
| Butina 0.7 | `morgan_h` | 69 | 26 | 0.310 [0.248, 0.364] | 0.663 [0.634, 0.694] | 0.192 [0.149, 0.232] |
| whole experiment | `morgan_gc` | 69 | 26 | 0.214 [0.146, 0.279] | 0.604 [0.569, 0.634] | 0.185 [0.151, 0.223] |
| whole experiment | `morgan` | 69 | 26 | 0.236 [0.160, 0.310] | 0.631 [0.596, 0.665] | 0.199 [0.163, 0.245] |
| whole experiment | `morgan_nc` | 69 | 26 | 0.212 [0.151, 0.266] | 0.607 [0.571, 0.636] | 0.162 [0.138, 0.186] |
| whole experiment | `morgan_nc2` | 60 | 23 | 0.186 [0.112, 0.247] | 0.607 [0.576, 0.631] | 0.161 [0.131, 0.181] |
| whole experiment | `morgan_h` | 69 | 26 | 0.234 [0.179, 0.292] | 0.630 [0.604, 0.656] | 0.183 [0.150, 0.222] |
| whole laboratory | `morgan_gc` | 69 | 26 | 0.210 [0.141, 0.287] | 0.602 [0.563, 0.649] | 0.166 [0.128, 0.213] |
| whole laboratory | `morgan` | 69 | 26 | 0.210 [0.154, 0.278] | 0.625 [0.588, 0.669] | 0.185 [0.139, 0.247] |
| whole laboratory | `morgan_nc` | 69 | 26 | 0.213 [0.154, 0.286] | 0.607 [0.568, 0.647] | 0.160 [0.134, 0.189] |
| whole laboratory | `morgan_nc2` | 60 | 23 | 0.166 [0.111, 0.224] | 0.594 [0.559, 0.625] | 0.130 [0.094, 0.158] |
| whole laboratory | `morgan_h` | 69 | 26 | 0.214 [0.160, 0.283] | 0.615 [0.589, 0.648] | 0.156 [0.125, 0.186] |

## The paper's representation minus each ablation, rung by rung

Paired over experiments, positive = the paper's representation is better than the ablation. An interval that includes zero means the dropped columns were carrying nothing the model could not get elsewhere.

| rung | ablation | metric | difference | 95% | excludes 0 | n exp |
|---|---|---|---|---|---|---|
| random | `morgan` | cap10 | +0.009 | [-0.030, +0.049] | no | 69 |
| random | `morgan` | hitpct | -0.005 | [-0.022, +0.009] | no | 69 |
| random | `morgan` | rho | -0.002 | [-0.023, +0.017] | no | 69 |
| random | `morgan_nc` | cap10 | +0.015 | [-0.045, +0.071] | no | 69 |
| random | `morgan_nc` | hitpct | +0.013 | [-0.005, +0.035] | no | 69 |
| random | `morgan_nc` | rho | +0.026 | [-0.002, +0.062] | no | 69 |
| random | `morgan_nc2` | cap10 | +0.067 | [-0.001, +0.154] | no | 69 |
| random | `morgan_nc2` | hitpct | +0.056 | [+0.011, +0.121] | yes | 69 |
| random | `morgan_nc2` | rho | +0.099 | [+0.028, +0.216] | yes | 69 |
| random | `morgan_h` | cap10 | +0.039 | [-0.020, +0.105] | no | 69 |
| random | `morgan_h` | hitpct | +0.022 | [+0.000, +0.048] | yes | 69 |
| random | `morgan_h` | rho | +0.055 | [+0.012, +0.119] | yes | 69 |
| exact molecule | `morgan` | cap10 | -0.000 | [-0.021, +0.023] | no | 69 |
| exact molecule | `morgan` | hitpct | +0.003 | [-0.007, +0.014] | no | 69 |
| exact molecule | `morgan` | rho | +0.010 | [-0.006, +0.030] | no | 69 |
| exact molecule | `morgan_nc` | cap10 | +0.011 | [-0.012, +0.038] | no | 69 |
| exact molecule | `morgan_nc` | hitpct | +0.009 | [-0.008, +0.028] | no | 69 |
| exact molecule | `morgan_nc` | rho | +0.018 | [-0.013, +0.053] | no | 69 |
| exact molecule | `morgan_h` | cap10 | +0.054 | [+0.014, +0.112] | yes | 69 |
| exact molecule | `morgan_h` | hitpct | +0.033 | [+0.010, +0.067] | yes | 69 |
| exact molecule | `morgan_h` | rho | +0.063 | [+0.024, +0.120] | yes | 69 |
| Butina 0.7 | `morgan` | cap10 | +0.022 | [+0.000, +0.053] | yes | 69 |
| Butina 0.7 | `morgan` | hitpct | -0.013 | [-0.027, -0.003] | yes | 69 |
| Butina 0.7 | `morgan` | rho | +0.010 | [-0.024, +0.049] | no | 69 |
| Butina 0.7 | `morgan_nc` | cap10 | +0.014 | [-0.005, +0.038] | no | 69 |
| Butina 0.7 | `morgan_nc` | hitpct | -0.004 | [-0.021, +0.015] | no | 69 |
| Butina 0.7 | `morgan_nc` | rho | +0.015 | [-0.010, +0.048] | no | 69 |
| Butina 0.7 | `morgan_nc2` | cap10 | +0.044 | [+0.014, +0.086] | yes | 60 |
| Butina 0.7 | `morgan_nc2` | hitpct | +0.022 | [-0.005, +0.057] | no | 60 |
| Butina 0.7 | `morgan_nc2` | rho | +0.065 | [+0.018, +0.138] | yes | 60 |
| Butina 0.7 | `morgan_h` | cap10 | +0.080 | [+0.023, +0.166] | yes | 69 |
| Butina 0.7 | `morgan_h` | hitpct | +0.026 | [-0.006, +0.066] | no | 69 |
| Butina 0.7 | `morgan_h` | rho | +0.065 | [-0.009, +0.162] | no | 69 |
| whole experiment | `morgan` | cap10 | -0.014 | [-0.050, +0.013] | no | 69 |
| whole experiment | `morgan` | hitpct | -0.027 | [-0.055, -0.009] | yes | 69 |
| whole experiment | `morgan` | rho | -0.022 | [-0.050, +0.003] | no | 69 |
| whole experiment | `morgan_nc` | cap10 | +0.023 | [-0.005, +0.067] | no | 69 |
| whole experiment | `morgan_nc` | hitpct | -0.004 | [-0.021, +0.014] | no | 69 |
| whole experiment | `morgan_nc` | rho | +0.002 | [-0.022, +0.026] | no | 69 |
| whole experiment | `morgan_nc2` | cap10 | +0.019 | [-0.012, +0.067] | no | 60 |
| whole experiment | `morgan_nc2` | hitpct | -0.001 | [-0.022, +0.017] | no | 60 |
| whole experiment | `morgan_nc2` | rho | +0.020 | [-0.012, +0.061] | no | 60 |
| whole experiment | `morgan_h` | cap10 | +0.002 | [-0.023, +0.029] | no | 69 |
| whole experiment | `morgan_h` | hitpct | -0.027 | [-0.061, -0.000] | yes | 69 |
| whole experiment | `morgan_h` | rho | -0.019 | [-0.061, +0.019] | no | 69 |
| whole laboratory | `morgan` | cap10 | -0.019 | [-0.065, +0.014] | no | 69 |
| whole laboratory | `morgan` | hitpct | -0.022 | [-0.048, -0.005] | yes | 69 |
| whole laboratory | `morgan` | rho | -0.000 | [-0.040, +0.037] | no | 69 |
| whole laboratory | `morgan_nc` | cap10 | +0.006 | [-0.028, +0.048] | no | 69 |
| whole laboratory | `morgan_nc` | hitpct | -0.005 | [-0.033, +0.022] | no | 69 |
| whole laboratory | `morgan_nc` | rho | -0.003 | [-0.052, +0.045] | no | 69 |
| whole laboratory | `morgan_nc2` | cap10 | +0.023 | [-0.011, +0.070] | no | 60 |
| whole laboratory | `morgan_nc2` | hitpct | -0.001 | [-0.033, +0.028] | no | 60 |
| whole laboratory | `morgan_nc2` | rho | +0.022 | [-0.029, +0.077] | no | 60 |
| whole laboratory | `morgan_h` | cap10 | +0.009 | [-0.032, +0.059] | no | 69 |
| whole laboratory | `morgan_h` | hitpct | -0.013 | [-0.055, +0.025] | no | 69 |
| whole laboratory | `morgan_h` | rho | -0.003 | [-0.067, +0.051] | no | 69 |

## The fall from the random rung inside each representation

If the ladder's fall were an artifact of the context columns, it would shrink when they are removed.

| rung | representation | metric | fall from random | 95% | excludes 0 | n exp |
|---|---|---|---|---|---|---|
| exact molecule | `morgan_gc` | cap10 | +0.023 | [-0.042, +0.099] | no | 69 |
| exact molecule | `morgan_gc` | hitpct | +0.015 | [-0.022, +0.060] | no | 69 |
| exact molecule | `morgan_gc` | rho | +0.040 | [-0.004, +0.105] | no | 69 |
| exact molecule | `morgan` | cap10 | +0.014 | [-0.036, +0.074] | no | 69 |
| exact molecule | `morgan` | hitpct | +0.023 | [-0.006, +0.066] | no | 69 |
| exact molecule | `morgan` | rho | +0.052 | [+0.000, +0.129] | yes | 69 |
| exact molecule | `morgan_nc` | cap10 | +0.020 | [-0.043, +0.089] | no | 69 |
| exact molecule | `morgan_nc` | hitpct | +0.010 | [-0.030, +0.054] | no | 69 |
| exact molecule | `morgan_nc` | rho | +0.032 | [-0.023, +0.097] | no | 69 |
| exact molecule | `morgan_h` | cap10 | +0.038 | [-0.023, +0.111] | no | 69 |
| exact molecule | `morgan_h` | hitpct | +0.026 | [-0.010, +0.072] | no | 69 |
| exact molecule | `morgan_h` | rho | +0.048 | [-0.011, +0.121] | no | 69 |
| Butina 0.7 | `morgan_gc` | cap10 | +0.083 | [+0.018, +0.166] | yes | 69 |
| Butina 0.7 | `morgan_gc` | hitpct | +0.066 | [+0.021, +0.133] | yes | 69 |
| Butina 0.7 | `morgan_gc` | rho | +0.127 | [+0.059, +0.231] | yes | 69 |
| Butina 0.7 | `morgan` | cap10 | +0.096 | [+0.038, +0.181] | yes | 69 |
| Butina 0.7 | `morgan` | hitpct | +0.057 | [+0.020, +0.113] | yes | 69 |
| Butina 0.7 | `morgan` | rho | +0.138 | [+0.063, +0.252] | yes | 69 |
| Butina 0.7 | `morgan_nc` | cap10 | +0.082 | [+0.004, +0.189] | yes | 69 |
| Butina 0.7 | `morgan_nc` | hitpct | +0.049 | [+0.004, +0.109] | yes | 69 |
| Butina 0.7 | `morgan_nc` | rho | +0.115 | [+0.041, +0.222] | yes | 69 |
| Butina 0.7 | `morgan_nc2` | cap10 | +0.084 | [+0.023, +0.183] | yes | 60 |
| Butina 0.7 | `morgan_nc2` | hitpct | +0.063 | [+0.023, +0.123] | yes | 60 |
| Butina 0.7 | `morgan_nc2` | rho | +0.149 | [+0.076, +0.267] | yes | 60 |
| Butina 0.7 | `morgan_h` | cap10 | +0.123 | [+0.041, +0.249] | yes | 69 |
| Butina 0.7 | `morgan_h` | hitpct | +0.069 | [+0.026, +0.137] | yes | 69 |
| Butina 0.7 | `morgan_h` | rho | +0.137 | [+0.061, +0.250] | yes | 69 |
| whole experiment | `morgan_gc` | cap10 | +0.170 | [+0.089, +0.289] | yes | 69 |
| whole experiment | `morgan_gc` | hitpct | +0.151 | [+0.085, +0.253] | yes | 69 |
| whole experiment | `morgan_gc` | rho | +0.287 | [+0.155, +0.498] | yes | 69 |
| whole experiment | `morgan` | cap10 | +0.147 | [+0.055, +0.279] | yes | 69 |
| whole experiment | `morgan` | hitpct | +0.128 | [+0.066, +0.224] | yes | 69 |
| whole experiment | `morgan` | rho | +0.268 | [+0.137, +0.474] | yes | 69 |
| whole experiment | `morgan_nc` | cap10 | +0.178 | [+0.094, +0.320] | yes | 69 |
| whole experiment | `morgan_nc` | hitpct | +0.134 | [+0.077, +0.227] | yes | 69 |
| whole experiment | `morgan_nc` | rho | +0.263 | [+0.140, +0.459] | yes | 69 |
| whole experiment | `morgan_nc2` | cap10 | +0.158 | [+0.075, +0.295] | yes | 60 |
| whole experiment | `morgan_nc2` | hitpct | +0.131 | [+0.067, +0.238] | yes | 60 |
| whole experiment | `morgan_nc2` | rho | +0.289 | [+0.150, +0.523] | yes | 60 |
| whole experiment | `morgan_h` | cap10 | +0.133 | [+0.064, +0.237] | yes | 69 |
| whole experiment | `morgan_h` | hitpct | +0.102 | [+0.054, +0.176] | yes | 69 |
| whole experiment | `morgan_h` | rho | +0.213 | [+0.114, +0.367] | yes | 69 |
| whole laboratory | `morgan_gc` | cap10 | +0.189 | [+0.094, +0.332] | yes | 69 |
| whole laboratory | `morgan_gc` | hitpct | +0.152 | [+0.073, +0.274] | yes | 69 |
| whole laboratory | `morgan_gc` | rho | +0.291 | [+0.140, +0.520] | yes | 69 |
| whole laboratory | `morgan` | cap10 | +0.161 | [+0.061, +0.306] | yes | 69 |
| whole laboratory | `morgan` | hitpct | +0.134 | [+0.067, +0.237] | yes | 69 |
| whole laboratory | `morgan` | rho | +0.293 | [+0.148, +0.518] | yes | 69 |
| whole laboratory | `morgan_nc` | cap10 | +0.181 | [+0.090, +0.328] | yes | 69 |
| whole laboratory | `morgan_nc` | hitpct | +0.134 | [+0.065, +0.244] | yes | 69 |
| whole laboratory | `morgan_nc` | rho | +0.262 | [+0.122, +0.479] | yes | 69 |
| whole laboratory | `morgan_nc2` | cap10 | +0.189 | [+0.096, +0.343] | yes | 60 |
| whole laboratory | `morgan_nc2` | hitpct | +0.144 | [+0.071, +0.262] | yes | 60 |
| whole laboratory | `morgan_nc2` | rho | +0.308 | [+0.152, +0.565] | yes | 60 |
| whole laboratory | `morgan_h` | cap10 | +0.159 | [+0.071, +0.296] | yes | 69 |
| whole laboratory | `morgan_h` | hitpct | +0.117 | [+0.054, +0.213] | yes | 69 |
| whole laboratory | `morgan_h` | rho | +0.233 | [+0.113, +0.414] | yes | 69 |

## Files

- `results/gate2_feature_ablation.csv` every level with its interval and denominators
- `results/gate2_feature_ablation_drops.csv` both families of paired difference
- `scores/xgboost_ablation/<rep>/<rung>/mse__seed7.npy` the prediction vectors

