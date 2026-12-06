# 02 Overlap

How much of the chemistry and the biological context of one source also appears in the others.

```bash
python3 -I results/02_overlap/scripts/a06_support.py
python3 -I results/02_overlap/scripts/a42_overlap_composition.py
```

Outputs: `outputs/a06_support.json`, `a06_support_binary.csv`, `a06_support_counts.csv` (nearest-neighbour support under
binary and count fingerprints) and `outputs/a42_overlap_composition.json` (which part of the overlap is a field benchmark
lipid). `load.py`, `features.py` and `splits.py` are helpers. Reads only `data/`. Runtime: minutes.
