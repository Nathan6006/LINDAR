# 01 Provenance recovery

Can the source of a measurement (laboratory, experiment, publication) be recovered from the lipid's chemistry, the
formulation and the biological context alone, with no label of the source among the inputs?

```bash
python3 -I results/01_provenance/scripts/prep.py            # first: fingerprints and Butina clusters -> outputs/cache/
python3 -I results/01_provenance/scripts/descriptive.py
python3 -I results/01_provenance/scripts/classify.py vitro  # long; also: vivo
python3 -I results/01_provenance/scripts/perm.py vitro      # long; also: vivo
python3 -I results/01_provenance/scripts/confusion.py
python3 -I results/01_provenance/scripts/extra.py
python3 -I results/01_provenance/scripts/make_supp_tables.py
```

`classify.py` and `perm.py` skip configurations already present in their output file. Delete the file to force a refit.
Features are built by `feats.py` (structure S, formulation F, grouped context GC; `context_groups.py` defines the
groups). Chance level is 1/S for S sources reaching the classifier; each output states its S.
Chemically grouped splits use Butina clusters on count ECFP4 (radius 2, 2048 bits) at Tanimoto 0.6 and 0.7.
`outputs/cache/` is re-creatable and not committed.
