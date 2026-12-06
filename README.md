# LINDAR: Lipid Nanoparticle Delivery Archive

![Figure 1. Study design and corpus composition](results/figures/outputs/fig1_study_design.png)

Data and analysis code for *Large-scale lipid nanoparticle data analysis reveals limits to model generalization and to structure-activity trends* (Liu and Lu).

LINDAR pools 58,918 published LNP delivery measurements (52,543 in vitro, 6,375 in vivo) from 91 publications and 39 laboratory groups in one 84-column schema. It extends [LNPDB](https://github.com/evancollins1/LNPDB) with 49 publications (40,491 measurements, 9,810 new ionizable lipids).

## Data

| file | contents |
|---|---|
| `data/data_vitro.csv` | in vitro rows, 70 experiments |
| `data/data_vivo.csv` | in vivo rows, 50 experiments |
| `data/curation_notes.csv` | curation text shared by an experiment arm |
| `data/Original_LNPDB.csv` | the LNPDB export this work started from |

One row is one ionizable lipid in one formulation in one experiment. Split on `Experiment_ID`; `Experiment_value` is a within-experiment z-score and is not poolable across experiments. Column definitions and how to restore full curation notes: [`data/README.md`](data/README.md).

## Reproducing the results

`results/README.md` maps every number in the paper to its script and output. Run from the repository root: `python3 -I results/04_ladder/scripts/ladder7.py`, or `sh results/run_all.sh` for everything. Install with `pip install -r environment/requirements.txt` (RDKit is pinned to 2025.9.6). Deep-learning results use cached predictions and are not retrained.

## License and citation

Code: MIT (`LICENSE`). Curated data: CC BY 4.0 (`LICENSE-DATA`). Records from LNPDB keep its MIT license (`NOTICE`).

Citation: *(to be added after posting)*
