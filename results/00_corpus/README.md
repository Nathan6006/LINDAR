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

Inputs (`inputs/`): `tag_rename.json` (experiment tag to the `Experiment_ID` form, used to join the upstream file) and
`ncbi_esummary.json` (the PubMed record of each cited PMID, used for the source table). Both are static downloads.
Also reads `data/Original_LNPDB.csv`. Runtime: seconds.
