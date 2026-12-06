"""How disjoint is the chemical support across sources, really?

Result 2 says ionizable lipids are approximately source-exclusive and that the paper's
task is therefore EXTRAPOLATION across near-disjoint support rather than robustness to
a shared distribution. That claim is the mechanism behind the whole paper -- it is why
domain-generalisation methods (IRM, group-DRO), which assume overlapping environments,
are argued not to apply.

TWO THINGS ARE RE-EXAMINED HERE.

**1. Exclusivity measured on identity.** What fraction of distinct lipids appear in
more than one `Experiment_ID`, in more than one `lab`, in more than one PMID? Reported
by count of lipids and by share of rows, because a benchmark lipid appearing in 30
experiments is one lipid but a great many rows, and the two framings answer different
questions.

**2. Support overlap measured on SIMILARITY, with a representation that can see the
difference.** Exclusivity by exact structure is a weak form of disjointness: two labs
could use non-identical but near-identical lipids, which is overlapping support for any
model. The right measure is the distribution of nearest-neighbour Tanimoto distance
from each held-out source's lipids to the training support.

The representation matters here more than anywhere else in the paper, and in a
direction that CUTS AGAINST the paper's own claim: binary ECFP4 collapses 49.8% of this
corpus's distinct chemistry into shared fingerprints, which makes distinct molecules
look IDENTICAL and therefore makes support look MORE overlapping than it is... while
simultaneously, because it cannot see chain length, it makes homologous series from
different labs look like the same point. Both
directions are live and the sign of the bias differs per result. So the honest
move is to compute the whole thing under both representations and report both.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load  # noqa: E402
from load import analysis_table                                   # noqa: E402
import features as F                                              # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "outputs")


def tanimoto_nn(A, B, block=256):
    """For each row of A, the max Tanimoto to any row of B.

    Computed as a MATRIX PRODUCT, not by materialising an (|A|, |B|, n_bits) array --
    the naive version needs |A| x |B| x 2048 floats, which for this corpus is tens of
    gigabytes and thrashes. For binary vectors:

        T(a, b) = |a & b| / (|a| + |b| - |a & b|)

    and |a & b| for 0/1 vectors is exactly the dot product, so one (block x |B|) gemm
    gives every intersection at once.

    For COUNT vectors the same identity does not hold (MinMax Tanimoto is not a dot
    product), so counts are binarised here and the fact is reported rather than hidden:
    what this function measures for `counts` is support overlap on the SET of
    substructures present, at the count representation's resolution. The quantity the
    paper needs is "is a held-out lab's chemistry near the training support", and
    presence/absence of radius-2 environments answers that; the count refinement
    matters for telling homologues apart, which is measured separately by the
    distinct-vector count.
    """
    A = (np.asarray(A) > 0).astype(np.float32)
    B = (np.asarray(B) > 0).astype(np.float32)
    nb = B.sum(axis=1)
    out = np.empty(A.shape[0], dtype=np.float32)
    for i in range(0, A.shape[0], block):
        a = A[i:i + block]
        inter = a @ B.T                       # (block, |B|) intersections
        na = a.sum(axis=1)[:, None]
        union = na + nb[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        out[i:i + block] = sim.max(axis=1)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = analysis_table("vitro", verbose=False)
    rep = {}

    # ---------------- 1. exclusivity by identity
    per = (df.groupby("IL_SMILES")
             .agg(n_exp=("Experiment_ID", "nunique"),
                  n_lab=("lab", "nunique"),
                  n_pmid=("Publication_PMID", "nunique"),
                  n_rows=("Experiment_ID", "size")).reset_index())
    tot_lipids = len(per)
    tot_rows = int(per["n_rows"].sum())
    ex = {}
    for key, lab in (("n_exp", "experiment"), ("n_lab", "lab"), ("n_pmid", "PMID")):
        multi = per[per[key] > 1]
        ex[lab] = {
            "lipids_in_more_than_one": int(len(multi)),
            "lipid_frac": float(len(multi) / tot_lipids),
            "rows_covered": int(multi["n_rows"].sum()),
            "row_frac": float(multi["n_rows"].sum() / tot_rows),
        }
        print(f"[a06] lipids in >1 {lab:10s}: {len(multi):5d} / {tot_lipids} "
              f"({len(multi)/tot_lipids:.2%} of lipids, "
              f"{multi['n_rows'].sum()/tot_rows:.2%} of rows)")
    rep["exclusivity"] = ex
    rep["distinct_lipids"] = tot_lipids

    # ---------------- 2. support overlap by similarity, both representations
    uniq = sorted(df["IL_SMILES"].unique())
    idx = {s: i for i, s in enumerate(uniq)}
    exp_of = df.groupby("IL_SMILES")["Experiment_ID"].apply(set).to_dict()
    lab_of = df.groupby("IL_SMILES")["lab"].apply(set).to_dict()

    for rep_name, counts in (("binary", False), ("counts", True)):
        X = F.morgan_matrix(uniq, counts=counts, verbose=False)
        # collapse check
        keys = {X[i].tobytes() for i in range(X.shape[0])}
        print(f"\n[a06] {rep_name}: {len(uniq)} lipids -> {len(keys)} distinct vectors")
        # leave-one-LAB-out nearest neighbour distance
        labs = sorted({l for s in uniq for l in lab_of[s]})
        rows = []
        for L in labs:
            held = [i for i, s in enumerate(uniq) if lab_of[s] == {L}]
            rest = [i for i, s in enumerate(uniq) if L not in lab_of[s]]
            if len(held) < 5 or len(rest) < 5:
                continue
            nn = tanimoto_nn(X[held], X[rest])
            rows.append({
                "lab": L, "n_held_lipids": len(held),
                "median_nn_tanimoto": float(np.median(nn)),
                "frac_nn_above_0.4": float(np.mean(nn > 0.4)),
                "frac_nn_above_0.7": float(np.mean(nn > 0.7)),
                "frac_nn_eq_1": float(np.mean(nn >= 0.999)),
            })
        t = pd.DataFrame(rows).sort_values("n_held_lipids", ascending=False)
        t.to_csv(os.path.join(OUT, f"a06_support_{rep_name}.csv"), index=False)
        rep[f"support_{rep_name}"] = {
            "n_labs": len(t),
            "median_of_median_nn": float(t["median_nn_tanimoto"].median()),
            "median_frac_above_0.7": float(t["frac_nn_above_0.7"].median()),
            "median_frac_identical": float(t["frac_nn_eq_1"].median()),
            "distinct_vectors": len(keys),
        }
        print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    with open(os.path.join(OUT, "a06_support.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(f"\nwrote {OUT}/a06_support.json")


if __name__ == "__main__":
    main()
