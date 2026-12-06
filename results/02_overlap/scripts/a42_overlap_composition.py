"""WHAT the molecular overlap under each protocol actually consists of.

WHY THIS MATTERS. The ladder shows LOSO and LOLO retaining ~20% exact-molecule
overlap with training and collapsing anyway, which already separates memorisation from
provenance. The stronger version is that **that overlap is almost
entirely field BENCHMARKS.**

Over all 63 held-out experiments: 29.2% of rows have their lipid somewhere
in training, and **89.1% of those overlapping rows are benchmark lipids**, leaving
non-benchmark overlap at **3.2%** of all rows. Derived here from the data.

THE ARGUMENT IT UPGRADES. R7 section 5 separately establishes that benchmark-only pairs
support ZERO measurable comparisons -- 88.1% of them share exactly one lipid, and the
two reaching n=3 both return rho = +1.0000. So the overlap LOSO retains **carries no
transferable structure-activity information**. The claim moves from

    "20% overlap and it collapses anyway"           (suggestive)
to
    "the only overlap it retains is uninformative"  (tight)

ONE READING TRAP, worth stating before anyone sees a high overlap number. A FORMULATION
screen varies composition at a fixed benchmark lipid, so it contributes total apparent
molecular overlap with **no chemical variation at all**. `LC_2024` and `WT_2026` are
100% overlap and 100% benchmark for exactly that reason. A high overlap percentage is
therefore not evidence of chemical similarity between screens.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load                                         # noqa: E402  (module used for load.results_dir)
from load import analysis_table                     # noqa: E402
import splits as H                                 # noqa: E402

# CASE-FOLDED match against the FULLER set. A 3-name case-folded rule gave 78.9% benchmark share and an 8-name EXACT
# rule gave 89.1%, on identical overlap totals. The gap was entirely the name set --
# and their exact set was silently empty on `cKK-E12`, because they listed the spelling
# they expected rather than the one the corpus uses (`CKK-E12`). So case-folded is
# robust to spelling and the fuller list is robust to omission; this is both.
# **An exact-set membership test is only as good as the spellings someone enumerated:
# the marker-list hazard of check_withdrawn_claims, one layer down.**
BENCH = ("dlin-mc3-dma", "sm-102", "alc-0315", "ckk-e12", "c12-200", "200c12")


def split_group(key_vals, min_test=8):
    key_vals = np.asarray(key_vals)
    out = []
    for g in sorted(set(key_vals)):
        te = np.where(key_vals == g)[0]
        if te.size < min_test:
            continue
        out.append((np.where(key_vals != g)[0], te))
    return out


def split_lipid_disjoint(smiles, n_folds=5, seed=42):
    uniq = sorted(set(smiles))
    rng = np.random.default_rng(seed)
    assign = dict(zip(uniq, rng.integers(0, n_folds, len(uniq))))
    f = np.array([assign[s] for s in smiles])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_folds)]


def main():
    df = analysis_table("vitro", verbose=False)
    smi = np.array(df["IL_SMILES"].tolist())
    exp = df["Experiment_ID"].to_numpy()
    lab = df["lab"].to_numpy()
    nm = df["IL_name"].astype(str).str.strip().str.lower()
    is_bench = nm.apply(lambda n: any(b in n for b in BENCH)).to_numpy()

    protocols = {
        "random": H.split_random(exp, n_folds=5, seed=42),
        "lipid_disjoint": split_lipid_disjoint(smi.tolist()),
        "LOSO": split_group(exp),
        "LOLO": split_group(lab),
    }

    res = {"_meta": {"rows": int(len(df)),
                     "benchmarks": list(BENCH),
                     "question": "of the test rows whose lipid IS in training, what "
                                 "fraction are field benchmarks?"}}
    # ERROR CLASS 112's COROLLARY, checked rather than assumed: a benchmark name that
    # matches nothing is indistinguishable from one that was never listed. The 8-name
    # exact set this replaced was silently empty on `cKK-E12`.
    #
    # AND THE GUARD MUST MEASURE THE PRE-FIX CONDITION, not merely the post-fix one.
    # A first version of this guard was blind exactly where the
    # bug had been: under case-folding, `cKK-E12` and `CKK-E12` both report 464 rows, so
    # a folded-only report says "0 names matching nothing", is perfectly correct, and
    # conceals that the misspelling was ever there. **A fix that makes a failure
    # impossible can also make it unobservable.**
    #
    # My tokens are lowercase by construction, so I cannot have a misspelled TOKEN --
    # but I have the same blind spot one step over: the folded rule silently absorbs
    # whatever case variation the DATA carries, and if anyone reverts to case-sensitive
    # matching that variation becomes a live bug again with this guard still green.
    # So report the distinct RAW spellings each token matches. That is the pre-fix
    # condition, stated.
    raw = df["IL_name"].astype(str).str.strip()
    coverage, spellings = {}, {}
    for b in BENCH:
        hit = nm.str.contains(b, regex=False)
        coverage[b] = int(hit.sum())
        spellings[b] = sorted({x for x in raw[hit].unique()})[:6]
    empty = [b for b, n in coverage.items() if n == 0]
    multi = {b: v for b, v in spellings.items() if len(v) > 1}
    res["benchmark_name_coverage"] = coverage
    res["benchmark_raw_spellings"] = spellings
    print(f"[a42] {len(df)} rows; benchmark rows overall: "
          f"{100*is_bench.mean():.1f}%")
    print("      name coverage: " +
          ", ".join(f"{b}={n}" for b, n in coverage.items()))
    if empty:
        print(f"      !! {len(empty)} benchmark name(s) match NOTHING: "
              f"{', '.join(empty)}")
        print("         A member matching nothing is indistinguishable from one "
              "never listed.")
    if multi:
        print("      case variation the FOLDED rule is absorbing (a case-sensitive "
              "rule would\n      split these, and this guard would still read green):")
        for b, v in multi.items():
            print(f"        {b:16s} {len(v)} spellings: {', '.join(v)}")
    else:
        print("      every token matches exactly ONE raw spelling, so a "
              "case-sensitive rule\n      would give the same answer here")
    print()
    print(f"  {'protocol':16s} {'row-wtd':>8s} {'fold-mean':>11s} "
          f"{'of which bench':>15s} {'non-bench overlap':>19s}")
    for name, folds in protocols.items():
        tot = ov = ovb = 0
        per_fold = []
        for tr, te in folds:
            trs = set(smi[tr])
            hit = np.array([s in trs for s in smi[te]])
            tot += te.size
            ov += int(hit.sum())
            ovb += int((hit & is_bench[te]).sum())
            per_fold.append(float(hit.mean()))
        # TWO AGGREGATIONS, AND THEY DIFFER BY NINE POINTS AT LOSO.
        # `overlap_pct` pools every held-out row, so a 11,696-row experiment dominates.
        # `overlap_pct_fold_mean` gives each held-out experiment equal weight, which is
        # what `a33`'s ladder reports and the aggregation that MATCHES its metric --
        # the EF there is a MEDIAN OVER EXPERIMENTS, so a row-weighted overlap would
        # describe a different population than the number it sits beside.
        # Two analyses disagreed (29.2% vs 20.5%) on what
        # looked like one quantity. Neither was wrong; neither said which it was.
        res[name] = {
            "overlap_pct": round(100 * ov / tot, 1),
            "overlap_pct_fold_mean": round(100 * float(np.mean(per_fold)), 1),
            "benchmark_share_of_overlap_pct": round(100 * ovb / ov, 1) if ov else None,
            "non_benchmark_overlap_pct": round(100 * (ov - ovb) / tot, 1),
            "folds": len(folds),
        }
        r = res[name]
        bs = r["benchmark_share_of_overlap_pct"]
        bs_s = "n/a" if bs is None else f"{bs:.1f}%"   # lipid-disjoint has NO overlap
        print(f"  {name:16s} {r['overlap_pct']:7.1f}% "
              f"{r['overlap_pct_fold_mean']:10.1f}% {bs_s:>15s} "
              f"{r['non_benchmark_overlap_pct']:18.1f}%")

    # the formulation-screen trap, by experiment
    per = []
    folds = protocols["LOSO"]
    for tr, te in folds:
        trs = set(smi[tr])
        hit = np.array([s in trs for s in smi[te]])
        if hit.sum() == 0:
            continue
        per.append({"experiment": str(exp[te][0]),
                    "overlap_pct": round(100 * hit.mean(), 1),
                    "benchmark_share_pct": round(100 * (hit & is_bench[te]).sum()
                                                 / hit.sum(), 1),
                    "n": int(te.size)})
    per.sort(key=lambda d: -d["overlap_pct"])
    res["per_experiment_LOSO_top"] = per[:8]
    print("\n  highest-overlap experiments under LOSO (a formulation screen varies "
          "composition\n  at a FIXED benchmark lipid, so total overlap with zero "
          "chemical variation):")
    for d in per[:6]:
        print(f"    {d['experiment']:12s} overlap {d['overlap_pct']:5.1f}%  "
              f"of which benchmark {d['benchmark_share_pct']:5.1f}%  (n={d['n']})")

    print("\n  So the overlap LOSO retains is almost entirely benchmark chemistry, and")
    print("  R7 section 5 shows benchmark-only pairs support ZERO measurable "
          "comparisons.")
    print("  The collapse cannot be memorisation of that overlap: it carries no "
          "transferable SAR.")

    os.makedirs(os.path.join(os.path.dirname(HERE), "outputs"), exist_ok=True)
    dst = os.path.join(os.path.dirname(HERE), "outputs", "a42_overlap_composition.json")
    with open(dst, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\n[a42] wrote {dst}")


if __name__ == "__main__":
    main()
