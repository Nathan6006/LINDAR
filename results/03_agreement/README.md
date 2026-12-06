# 03 Agreement

Agreement between experiments that measured the same lipid, against the agreement of replicates inside one experiment.

```bash
python3 -I results/03_agreement/scripts/agreement.py
```

Outputs: `outputs/agreement.json` (shared-lipid pairs across and within laboratories, within-run and between-run
replicate agreement, in vitro against in vivo), `pairs.csv`, `ivv_pairs.csv`. Inputs: `inputs/replicate_values_long.csv`
(replicate-level values behind the within-run reference) and `inputs/ac2025_phase_repeats.json` (repeat structure of one
multi-phase publication). `a66_paired_assay_transfer.py` and `evidence_helpers.py` are helpers. Runtime: seconds.
