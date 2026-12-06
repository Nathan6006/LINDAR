"""The reweighting diagnostics behind the matched-chemistry penalties.

The matched-chemistry comparison asks whether the whole-experiment and whole-laboratory rungs are
worse than a chemistry-only hold-out AT THE SAME nearest-training chemical distance. It does that by
post-stratifying: the chemistry pool is reweighted cell by cell to the target rung's cell masses, and
a cell with no support on either side is dropped from both sides. A reweighted comparison is only as
good as its overlap, so this script publishes what the reweighting actually did before the penalty is
quoted:

  overlap        how many cells carry target mass, how many of those the pool can support, and what
                 share of the target's mass the surviving cells carry (coverage).
  weights        how concentrated the target's cell mass is. A penalty resting on one cell is not a
                 matched comparison. Reported as the largest single cell's share, the Herfindahl
                 index of the cell shares, and the effective number of cells (1 / Herfindahl).
  scaling cost   the pool's raw row count in a cell against its effective count after the cell is
                 rescaled to the target's mass. A cell the pool barely covers is upweighted hard and
                 contributes variance rather than information.
  penalties      every signed penalty with its paired lab-bootstrap interval, under both cell rules
                 (all supported cells, and the minimum-support sensitivity), restated from
                 matched_mse.py so the diagnostics and the estimate are read side by side.

Nothing is recomputed from score vectors here: the per-cell counts, weights and penalties are the
ones matched_mse.py wrote, and this script derives the overlap and concentration summaries from them.
Default cell mode is `whole` (one axis of whole-lipid nearest-training count-Tanimoto), the mode every
section 2.5 number uses; pass GATE2_MATCHED_SUFFIX="" for the head/tail mode.

Reads  ../results/matched_mse<suffix>_cells.csv, _estimates.csv, _by_split.csv
Writes ../results/GATE2_MATCHED_DIAGNOSTICS.md, ../results/gate2_matched_overlap.csv

  python3 -I -B gate2_matched_diagnostics.py
"""
import os, sys, csv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
RES = OUT
SUF = os.environ.get("GATE2_MATCHED_SUFFIX", "_whole")
MODE = "whole-lipid nearest-training Tanimoto (one axis)" if SUF == "_whole" else "joint head-group x tail similarity cells"


def rd(name):
    p = os.path.join(MATCHED, f"matched_mse{SUF}_{name}.csv")
    if not os.path.exists(p):
        sys.exit(f"missing {os.path.normpath(p)}; run matched_mse.py first")
    return list(csv.DictReader(open(p)))


cells = rd("cells")
est = rd("estimates")
bysplit = rd("by_split")
f = float
i = int

# ---- per (target, pool) overlap and weight concentration ---------------------------------------
groups = {}
for c in cells:
    groups.setdefault((c["target"], c["pool"]), []).append(c)

over = []
for (tgt, pool), cs in sorted(groups.items()):
    shares = [f(c["target_weight_share"]) for c in cs]
    tot = sum(shares)
    sh = [s / tot for s in shares] if tot else shares
    hhi = sum(s * s for s in sh)
    ntar = sum(i(c["n_target_rows"]) for c in cs)
    npool = sum(i(c["n_pool_rows_total"]) for c in cs)
    eff = sum(f(c["pool_effective_n_after_scaling"]) for c in cs)
    nph = sum(i(c["n_pool_hits_total"]) for c in cs)                # the effective count is in HIT units
    thin = [c for c in cs if i(c["n_pool_hits_total"]) < i(c["n_target_hits"]) / 10]
    over.append(dict(
        target=tgt, pool=pool, cell_mode=MODE,
        n_cells_supported=len(cs),
        target_rows_in_supported_cells=ntar,
        pool_rows_in_supported_cells=npool,
        pool_effective_hits_after_scaling=round(eff, 1),
        scaling_efficiency=round(eff / nph, 4) if nph else "",
        largest_cell_target_mass_share=round(max(sh), 4) if sh else "",
        herfindahl_of_cell_shares=round(hhi, 4),
        effective_number_of_cells=round(1 / hhi, 2) if hhi else "",
        cells_where_pool_hits_under_a_tenth_of_target=len(thin),
        target_mass_in_those_cells=round(sum(sh[cs.index(c)] for c in thin), 4),
        n_target_hits=sum(i(c["n_target_hits"]) for c in cs),
        n_pool_hits_total=nph,
        n_pool_distinct_hits=sum(i(c["n_pool_distinct_hits"]) for c in cs),
    ))

with open(os.path.join(RES, "gate2_matched_overlap.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(over[0]))
    w.writeheader(); w.writerows(over)

# ---- report --------------------------------------------------------------------------------------
L = ["# Reweighting overlap and weight diagnostics for the matched-chemistry penalty",
     "",
     f"Cell mode `{SUF.lstrip('_') or 'headtail'}`: {MODE}. Derived by "
     "`generalization_analysis/code/gate2_matched_diagnostics.py` from the per-cell counts and weights "
     "`matched_mse.py` wrote, so the diagnostics and the estimate come from one run.",
     "",
     "## Overlap and concentration", "",
     "A cell is supported when both the target rung and the chemistry pool have units in it; unsupported "
     "cells are dropped from both sides. `scaling efficiency` is the pool's effective hit count after it is "
     "rescaled to the target's cell masses, divided by its raw hit count, so 1.0 means the pool already had "
     "the target's chemistry profile and a small value means the match was bought with heavy upweighting. "
     "`effective number of cells` is the reciprocal Herfindahl index of the target's cell mass, so a value "
     "near 1 would mean the penalty rests on a single chemical distance bin.",
     "",
     "| target | pool | supported cells | effective cells | largest cell's mass | target rows | pool rows | "
     "target hits | pool hits | pool effective hits | scaling efficiency | thin cells | mass in thin cells |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for o in over:
    L.append(f"| {o['target']} | {o['pool']} | {o['n_cells_supported']} | {o['effective_number_of_cells']} | "
             f"{o['largest_cell_target_mass_share']} | {o['target_rows_in_supported_cells']:,} | "
             f"{o['pool_rows_in_supported_cells']:,} | {o['n_target_hits']:,} | {o['n_pool_hits_total']:,} | "
             f"{o['pool_effective_hits_after_scaling']:,} | "
             f"{o['scaling_efficiency']} | {o['cells_where_pool_hits_under_a_tenth_of_target']} | "
             f"{o['target_mass_in_those_cells']} |")
L += ["", "A thin cell is one where the pool holds fewer than a tenth of the target's hits; its mass is the "
      "share of the target's weight that sits in such cells, which is the part of the penalty that depends "
      "most on upweighting a small pool.", ""]

L += ["## Signed penalties with their intervals", "",
      "Penalty = target rung minus matched chemistry, so a negative value means the target rung is worse than "
      "a chemistry-only hold-out at the same chemical distance. Intervals are the paired lab bootstrap "
      "(laboratories resampled with replacement, the same resample on both sides). `coverage` is the share of "
      "the target's cell mass the quoted cells carry, so a value below 1 under the minimum-support rule is the "
      "mass that rule discards.", "",
      "| target | pool | metric | cell rule | target level | matched chemistry | penalty | 95% | excludes 0 | coverage |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for e in est:
    L.append(f"| {e['target']} | {e['pool']} | {e['metric']} | {e['cell_rule']} | "
             f"{f(e['target_level_on_supported']):.3f} | {f(e['matched_chemistry_level']):.3f} | "
             f"{f(e['penalty_target_minus_chemistry']):+.4f} | "
             f"[{f(e['lo']):+.4f}, {f(e['hi']):+.4f}] | {'yes' if e['excludes_zero'] == '1' else 'no'} | "
             f"{f(e['coverage_of_target_mass']):.4f} |")

nz = sum(1 for e in est if e["excludes_zero"] == "1")
L += ["", f"{nz} of {len(est)} penalties exclude zero. The exceptions are listed here rather than left to the table:", ""]
for e in est:
    if e["excludes_zero"] != "1":
        L.append(f"- {e['target']} against {e['pool']}, {e['metric']}, {e['cell_rule']}: "
                 f"{f(e['penalty_target_minus_chemistry']):+.4f} [{f(e['lo']):+.4f}, {f(e['hi']):+.4f}]")
if nz == len(est):
    L.append("- none")

L += ["", "## Target rung against each chemistry split on its own", "",
      "The pooled comparison stacks the chemistry splits. This is the same penalty computed against one split at "
      "a time, which shows whether the result depends on which chemistry hold-out supplies the match.", "",
      "| target | chemistry split | metric | target level | matched level | penalty | 95% | coverage |",
      "|---|---|---|---|---|---|---|---|"]
for r in bysplit:
    L.append(f"| {r['target']} | {r['pool_split']} | {r['metric']} | "
             f"{f(r['target_level_on_supported']):.3f} | {f(r['matched_level']):.3f} | "
             f"{f(r['penalty_target_minus_chemistry']):+.4f} | [{f(r['lo']):+.4f}, {f(r['hi']):+.4f}] | "
             f"{f(r['coverage_of_target_mass']):.3f} |")

L += ["", "## Files", "",
      "- `results/gate2_matched_overlap.csv` the overlap and concentration summary above",
      f"- `results/matched_mse{SUF}_cells.csv` every supported cell with its counts, weight share and contribution",
      f"- `results/matched_mse{SUF}_estimates.csv` the penalties and intervals",
      f"- `results/matched_mse{SUF}_by_split.csv` the target against each chemistry split", ""]

open(os.path.join(RES, "GATE2_MATCHED_DIAGNOSTICS.md"), "w").write("\n".join(L) + "\n")
for o in over:
    print(f"{o['target']:5s} {o['pool'][:34]:34s} cells {o['n_cells_supported']:3d} "
          f"eff_cells {o['effective_number_of_cells']} max_share {o['largest_cell_target_mass_share']} "
          f"scaling_eff {o['scaling_efficiency']} thin {o['cells_where_pool_hits_under_a_tenth_of_target']}")
print(f"{nz} of {len(est)} penalties exclude zero")
print(f"-> {os.path.normpath(os.path.join(RES, 'GATE2_MATCHED_DIAGNOSTICS.md'))}")
