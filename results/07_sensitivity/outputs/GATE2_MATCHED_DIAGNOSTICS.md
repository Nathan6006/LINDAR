# Reweighting overlap and weight diagnostics for the matched-chemistry penalty

Cell mode `whole`: whole-lipid nearest-training Tanimoto (one axis). Derived by `generalization_analysis/code/gate2_matched_diagnostics.py` from the per-cell counts and weights `matched_mse.py` wrote, so the diagnostics and the estimate come from one run.

## Overlap and concentration

A cell is supported when both the target rung and the chemistry pool have units in it; unsupported cells are dropped from both sides. `scaling efficiency` is the pool's effective hit count after it is rescaled to the target's cell masses, divided by its raw hit count, so 1.0 means the pool already had the target's chemistry profile and a small value means the match was bought with heavy upweighting. `effective number of cells` is the reciprocal Herfindahl index of the target's cell mass, so a value near 1 would mean the penalty rests on a single chemical distance bin.

| target | pool | supported cells | effective cells | largest cell's mass | target rows | pool rows | target hits | pool hits | pool effective hits | scaling efficiency | thin cells | mass in thin cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EXP7 | all chemistry (with head/tail splits) | 25 | 10.52 | 0.2141 | 52,257 | 418,056 | 6,197 | 49,576 | 5,529.9 | 0.1115 | 0 | 0 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | 25 | 10.52 | 0.2141 | 52,257 | 261,285 | 6,197 | 30,985 | 3,646.5 | 0.1177 | 1 | 0.0622 |
| LAB7 | all chemistry (with head/tail splits) | 25 | 9.16 | 0.2232 | 52,257 | 418,056 | 6,197 | 49,576 | 5,529.9 | 0.1115 | 0 | 0 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | 25 | 9.16 | 0.2232 | 52,257 | 261,285 | 6,197 | 30,985 | 3,646.5 | 0.1177 | 1 | 0.0699 |

A thin cell is one where the pool holds fewer than a tenth of the target's hits; its mass is the share of the target's weight that sits in such cells, which is the part of the penalty that depends most on upweighting a small pool.

## Signed penalties with their intervals

Penalty = target rung minus matched chemistry, so a negative value means the target rung is worse than a chemistry-only hold-out at the same chemical distance. Intervals are the paired lab bootstrap (laboratories resampled with replacement, the same resample on both sides). `coverage` is the share of the target's cell mass the quoted cells carry, so a value below 1 under the minimum-support rule is the mass that rule discards.

| target | pool | metric | cell rule | target level | matched chemistry | penalty | 95% | excludes 0 | coverage |
|---|---|---|---|---|---|---|---|---|---|
| EXP7 | all chemistry (with head/tail splits) | rho | all supported cells | 0.214 | 0.356 | -0.1421 | [-0.2064, -0.0846] | yes | 1.0000 |
| EXP7 | all chemistry (with head/tail splits) | rho | min-support cells only | 0.214 | 0.356 | -0.1421 | [-0.2045, -0.0552] | yes | 1.0000 |
| EXP7 | all chemistry (with head/tail splits) | hitpct | all supported cells | 0.604 | 0.673 | -0.0696 | [-0.1036, -0.0381] | yes | 1.0000 |
| EXP7 | all chemistry (with head/tail splits) | hitpct | min-support cells only | 0.604 | 0.673 | -0.0696 | [-0.1058, -0.0387] | yes | 1.0000 |
| EXP7 | all chemistry (with head/tail splits) | cap10 | all supported cells | 0.185 | 0.244 | -0.0589 | [-0.1185, -0.0120] | yes | 1.0000 |
| EXP7 | all chemistry (with head/tail splits) | cap10 | min-support cells only | 0.185 | 0.244 | -0.0589 | [-0.1186, -0.0110] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | rho | all supported cells | 0.214 | 0.378 | -0.1642 | [-0.2312, -0.0992] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | rho | min-support cells only | 0.214 | 0.378 | -0.1642 | [-0.2317, -0.0746] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | hitpct | all supported cells | 0.604 | 0.673 | -0.0692 | [-0.1053, -0.0307] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | hitpct | min-support cells only | 0.604 | 0.673 | -0.0692 | [-0.1174, -0.0380] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | cap10 | all supported cells | 0.185 | 0.261 | -0.0763 | [-0.1413, -0.0218] | yes | 1.0000 |
| EXP7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | cap10 | min-support cells only | 0.185 | 0.261 | -0.0763 | [-0.1434, -0.0158] | yes | 1.0000 |
| LAB7 | all chemistry (with head/tail splits) | rho | all supported cells | 0.210 | 0.339 | -0.1288 | [-0.1896, -0.0543] | yes | 1.0000 |
| LAB7 | all chemistry (with head/tail splits) | rho | min-support cells only | 0.207 | 0.330 | -0.1227 | [-0.1819, -0.0212] | yes | 0.9581 |
| LAB7 | all chemistry (with head/tail splits) | hitpct | all supported cells | 0.602 | 0.659 | -0.0573 | [-0.0992, -0.0124] | yes | 1.0000 |
| LAB7 | all chemistry (with head/tail splits) | hitpct | min-support cells only | 0.601 | 0.657 | -0.0560 | [-0.0962, -0.0099] | yes | 0.9576 |
| LAB7 | all chemistry (with head/tail splits) | cap10 | all supported cells | 0.166 | 0.223 | -0.0578 | [-0.0976, -0.0192] | yes | 1.0000 |
| LAB7 | all chemistry (with head/tail splits) | cap10 | min-support cells only | 0.165 | 0.221 | -0.0554 | [-0.0954, -0.0152] | yes | 0.9576 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | rho | all supported cells | 0.210 | 0.361 | -0.1506 | [-0.2175, -0.0731] | yes | 1.0000 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | rho | min-support cells only | 0.207 | 0.349 | -0.1412 | [-0.2101, -0.0399] | yes | 0.9581 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | hitpct | all supported cells | 0.602 | 0.653 | -0.0512 | [-0.0931, +0.0139] | no | 1.0000 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | hitpct | min-support cells only | 0.601 | 0.650 | -0.0494 | [-0.0972, +0.0020] | no | 0.9576 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | cap10 | all supported cells | 0.166 | 0.233 | -0.0677 | [-0.1097, -0.0153] | yes | 1.0000 |
| LAB7 | whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7) | cap10 | min-support cells only | 0.165 | 0.230 | -0.0652 | [-0.1045, -0.0083] | yes | 0.9576 |

22 of 24 penalties exclude zero. The exceptions are listed here rather than left to the table:

- LAB7 against whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7), hitpct, all supported cells: -0.0512 [-0.0931, +0.0139]
- LAB7 against whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7), hitpct, min-support cells only: -0.0494 [-0.0972, +0.0020]

## Target rung against each chemistry split on its own

The pooled comparison stacks the chemistry splits. This is the same penalty computed against one split at a time, which shows whether the result depends on which chemistry hold-out supplies the match.

| target | chemistry split | metric | target level | matched level | penalty | 95% | coverage |
|---|---|---|---|---|---|---|---|
| EXP7 | RAND7 | rho | 0.214 | 0.479 | -0.2645 | [-0.3338, -0.1958] | 1.000 |
| EXP7 | RAND7 | hitpct | 0.617 | 0.775 | -0.1585 | [-0.1997, -0.0641] | 0.692 |
| EXP7 | RAND7 | cap10 | 0.212 | 0.355 | -0.1429 | [-0.2696, +0.0560] | 0.692 |
| EXP7 | MOL7 | rho | 0.214 | 0.413 | -0.1987 | [-0.2780, -0.1188] | 1.000 |
| EXP7 | MOL7 | hitpct | 0.614 | 0.742 | -0.1273 | [-0.1844, -0.0520] | 0.740 |
| EXP7 | MOL7 | cap10 | 0.210 | 0.358 | -0.1484 | [-0.2510, -0.0122] | 0.740 |
| EXP7 | BUT50_7 | rho | 0.212 | 0.319 | -0.1066 | [-0.1886, -0.0425] | 0.811 |
| EXP7 | BUT50_7 | hitpct | 0.587 | 0.654 | -0.0672 | [-0.1269, -0.0190] | 0.786 |
| EXP7 | BUT50_7 | cap10 | 0.154 | 0.255 | -0.1014 | [-0.1924, -0.0122] | 0.786 |
| EXP7 | BUT60_7 | rho | 0.212 | 0.345 | -0.1334 | [-0.2160, -0.0678] | 0.811 |
| EXP7 | BUT60_7 | hitpct | 0.587 | 0.638 | -0.0518 | [-0.1014, -0.0158] | 0.786 |
| EXP7 | BUT60_7 | cap10 | 0.154 | 0.187 | -0.0332 | [-0.1036, +0.0199] | 0.786 |
| EXP7 | BUT70_7 | rho | 0.212 | 0.379 | -0.1673 | [-0.2640, -0.0967] | 0.811 |
| EXP7 | BUT70_7 | hitpct | 0.587 | 0.687 | -0.1000 | [-0.1663, -0.0077] | 0.786 |
| EXP7 | BUT70_7 | cap10 | 0.154 | 0.260 | -0.1059 | [-0.1906, -0.0206] | 0.786 |
| EXP7 | HEAD30_7 | rho | 0.214 | 0.309 | -0.0948 | [-0.1755, -0.0210] | 1.000 |
| EXP7 | HEAD30_7 | hitpct | 0.604 | 0.653 | -0.0490 | [-0.0990, -0.0108] | 1.000 |
| EXP7 | HEAD30_7 | cap10 | 0.185 | 0.201 | -0.0160 | [-0.0680, +0.0380] | 1.000 |
| EXP7 | HEAD50_7 | rho | 0.214 | 0.322 | -0.1075 | [-0.1783, -0.0228] | 1.000 |
| EXP7 | HEAD50_7 | hitpct | 0.604 | 0.670 | -0.0661 | [-0.1145, +0.0017] | 1.000 |
| EXP7 | HEAD50_7 | cap10 | 0.185 | 0.178 | +0.0072 | [-0.0355, +0.0632] | 1.000 |
| EXP7 | TAIL60_7 | rho | 0.214 | 0.290 | -0.0759 | [-0.1430, -0.0149] | 1.000 |
| EXP7 | TAIL60_7 | hitpct | 0.604 | 0.638 | -0.0343 | [-0.1214, +0.0205] | 1.000 |
| EXP7 | TAIL60_7 | cap10 | 0.185 | 0.176 | +0.0088 | [-0.0582, +0.0652] | 1.000 |
| LAB7 | RAND7 | rho | 0.210 | 0.463 | -0.2531 | [-0.3259, -0.1654] | 1.000 |
| LAB7 | RAND7 | hitpct | 0.604 | 0.790 | -0.1854 | [-0.2448, -0.0610] | 0.607 |
| LAB7 | RAND7 | cap10 | 0.188 | 0.350 | -0.1622 | [-0.3235, +0.1028] | 0.607 |
| LAB7 | MOL7 | rho | 0.210 | 0.402 | -0.1921 | [-0.2741, -0.1013] | 1.000 |
| LAB7 | MOL7 | hitpct | 0.603 | 0.736 | -0.1334 | [-0.1892, -0.0397] | 0.658 |
| LAB7 | MOL7 | cap10 | 0.181 | 0.333 | -0.1522 | [-0.2434, +0.0052] | 0.658 |
| LAB7 | BUT50_7 | rho | 0.217 | 0.297 | -0.0800 | [-0.1669, +0.0254] | 0.837 |
| LAB7 | BUT50_7 | hitpct | 0.594 | 0.628 | -0.0340 | [-0.0854, +0.0370] | 0.816 |
| LAB7 | BUT50_7 | cap10 | 0.152 | 0.220 | -0.0675 | [-0.1243, +0.0113] | 0.816 |
| LAB7 | BUT60_7 | rho | 0.217 | 0.339 | -0.1224 | [-0.2333, -0.0161] | 0.837 |
| LAB7 | BUT60_7 | hitpct | 0.594 | 0.619 | -0.0251 | [-0.0884, +0.0298] | 0.816 |
| LAB7 | BUT60_7 | cap10 | 0.152 | 0.160 | -0.0072 | [-0.0810, +0.0411] | 0.816 |
| LAB7 | BUT70_7 | rho | 0.217 | 0.363 | -0.1461 | [-0.2586, -0.0383] | 0.837 |
| LAB7 | BUT70_7 | hitpct | 0.594 | 0.682 | -0.0875 | [-0.1568, +0.0631] | 0.816 |
| LAB7 | BUT70_7 | cap10 | 0.152 | 0.246 | -0.0933 | [-0.1849, +0.0246] | 0.816 |
| LAB7 | HEAD30_7 | rho | 0.210 | 0.309 | -0.0983 | [-0.1600, -0.0217] | 1.000 |
| LAB7 | HEAD30_7 | hitpct | 0.602 | 0.654 | -0.0519 | [-0.0961, -0.0120] | 1.000 |
| LAB7 | HEAD30_7 | cap10 | 0.166 | 0.201 | -0.0353 | [-0.0926, +0.0217] | 1.000 |
| LAB7 | HEAD50_7 | rho | 0.210 | 0.313 | -0.1031 | [-0.1761, +0.0046] | 1.000 |
| LAB7 | HEAD50_7 | hitpct | 0.602 | 0.659 | -0.0563 | [-0.1110, +0.0214] | 1.000 |
| LAB7 | HEAD50_7 | cap10 | 0.166 | 0.157 | +0.0084 | [-0.0357, +0.0739] | 1.000 |
| LAB7 | TAIL60_7 | rho | 0.210 | 0.273 | -0.0624 | [-0.1264, +0.0231] | 1.000 |
| LAB7 | TAIL60_7 | hitpct | 0.602 | 0.629 | -0.0264 | [-0.1205, +0.0421] | 1.000 |
| LAB7 | TAIL60_7 | cap10 | 0.166 | 0.171 | -0.0053 | [-0.0742, +0.0563] | 1.000 |

## Files

- `results/gate2_matched_overlap.csv` the overlap and concentration summary above
- `results/matched_mse_whole_cells.csv` every supported cell with its counts, weight share and contribution
- `results/matched_mse_whole_estimates.csv` the penalties and intervals
- `results/matched_mse_whole_by_split.csv` the target against each chemistry split

