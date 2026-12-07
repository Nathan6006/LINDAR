# 00 Corpus

Describes the corpus in `data/` and the sources it was assembled from.

```bash
python3 -I results/00_corpus/scripts/corpus.py
python3 -I results/00_corpus/scripts/make_supp_table1.py
```

| file | content |
|---|---|
| `outputs/corpus.json` | sizes, laboratory and publication shares, cargo and cell-line shares, comparison with upstream LNPDB |
| `outputs/Supplementary_Table_1.xlsx`, `Supplementary_Table_1__Data_sources.csv` | one row per publication: experiments, rows, lipids, laboratory |
| `outputs/Supplementary_Table_3__LNPDB_change_log.csv` | Supplementary Table 3: for each of the 42 experiments carried over from LNPDB, what re-auditing it against its source documents changed and how many rows each change affected |

Inputs (`inputs/`): `tag_rename.json` (experiment tag to the `Experiment_ID` form, used to join the upstream file) and
`ncbi_esummary.json` (the PubMed record of each cited PMID, used for the source table). Both are static downloads.
Also reads `data/Original_LNPDB.csv`. Runtime: seconds.

Supplementary Table 3 is shipped as a result, not rebuilt here. It comes from a cell-by-cell comparison of `data/Original_LNPDB.csv` with the released
files, and that comparison also reads the rows held outside the dataset (measured endpoints outside the transfection scope, and catalogued structures
with no measured endpoint), which are not part of this repository.
