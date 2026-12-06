"""Hit definitions, the size-proportional k and the per-experiment hit-rate / enrichment aggregation used by lab.py.

`label_rel_duet`: hit = the top min(10, max(1, round(n/30))) rows of an experiment (reference rule); lab.py evaluates with the top 10% instead.
`k_for_n_frac`: k = max(5, min(50, round(0.10 n))). The random floor of hit rate at k is analytic, n_hits / n.
"""
import numpy as np
from scipy.stats import rankdata


# --------------------------------------------------------------- hit definitions
def label_rel_duet(y, q_lo=0.50, q_mid=0.90, hit_frac=1.0 / 30.0, hit_cap=10):
    """Hit labels (3 = hit class) from a within-experiment value vector, the reference hit rule.

    rel in {0,1,2,3}; rel == 3 is the hit class, defined as the top
    min(hit_cap, max(1, round(n * hit_frac))) rows BY VALUE within the experiment.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    pct = rankdata(y, method="average") / n
    rel = np.zeros(n, dtype=np.int64)
    rel[pct > q_lo] = 1
    rel[pct > q_mid] = 2
    k_hit = max(1, int(round(n * hit_frac)))
    if hit_cap is not None:
        k_hit = int(min(hit_cap, k_hit))
    rel[rankdata(-y, method="min") <= k_hit] = 3
    return rel


def add_rel_duet(df, value_col="Experiment_value", out="rel_duet", min_n=8,
                 hit_cap=10, hit_frac=1.0 / 30.0):
    """Per-experiment `label_rel_duet`, written as a column. Experiments below min_n or
    with a constant label get rel = 0 everywhere (and are inadmissible downstream).

    `rankdata(-y, method="min") <= k_hit` can select MORE than k_hit rows when the
    experiment ties at the top; that is the reference's own behaviour and is kept.
    """
    df = df.copy()
    df[out] = 0
    for e, g in df.groupby("Experiment_ID"):
        v = g[value_col].to_numpy(dtype=float)
        if v.size < min_n or np.allclose(v, v[0]):
            continue
        df.loc[g.index, out] = label_rel_duet(v, hit_frac=hit_frac, hit_cap=hit_cap)
    return df


# --------------------------------------------------------------- k definitions
def k_for_n_frac(n, k_frac=0.10, k_min=5, k_max=50):
    """Size-proportional k used by the ladder."""
    return int(min(n, max(k_min, min(k_max, int(round(k_frac * n))))))


def resolve_k(k_spec, n):
    return k_for_n_frac(n) if k_spec == "frac" else int(min(int(k_spec), n))


# --------------------------------------------------------------- the metric
def hit_rate_at_k(rel, scores, k):
    """Fraction of the model's top-k rows that are hits. Reference: within_exp_lambdarank2.py:378."""
    rel = np.asarray(rel, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    k = int(min(k, len(scores)))
    if k <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")[:k]
    return float(np.mean(rel[order] == 3))


def per_experiment_rows(scores, rel, exp_ids, idx, k_spec, min_n=8):
    """One row per ADMISSIBLE held-out experiment: n, k, base rate, hit_rate@k, EF.

    Admissibility follows the reference: n >= min_n, at least two rel levels, and at
    least one hit in the evaluated rows. Every excluded experiment is counted, never
    silently dropped -- a metric whose denominator moves between arms is not a metric.
    """
    exp_ids = np.asarray(exp_ids)
    rel = np.asarray(rel, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    idx = np.asarray(idx)
    rows, excluded = [], {"n_below_min": 0, "no_hits": 0, "one_level": 0}
    for e in np.unique(exp_ids[idx]):
        sel = idx[exp_ids[idx] == e]
        if sel.size < min_n:
            excluded["n_below_min"] += 1
            continue
        r = rel[sel]
        if not np.any(r == 3):
            excluded["no_hits"] += 1
            continue
        if np.unique(r).size < 2:
            excluded["one_level"] += 1
            continue
        k = resolve_k(k_spec, sel.size)
        base = float(np.mean(r == 3))
        hr = hit_rate_at_k(r, scores[sel], k)
        rows.append({"experiment": str(e), "n": int(sel.size), "k": int(k),
                     "n_hits": int((r == 3).sum()), "base": base,
                     "hit_rate": hr, "ef": hr / base})
    return rows, excluded


def aggregate(rows, how):
    """`ratio_of_means` is the reference's aggregation (analyze.py:395-400): the mean
    hit rate over admissible experiments divided by the mean floor over the same ones.
    `median_ef` is this workspace's (a08_fix_within_exp.median_ef). They are NOT
    interchangeable: ratio-of-means is dominated by the experiments with the smallest
    base rate, i.e. the largest ones, because EF_e = hit_rate_e / base_e enters the
    numerator and denominator separately.
    """
    if not rows:
        return float("nan")
    hr = np.array([r["hit_rate"] for r in rows], dtype=float)
    base = np.array([r["base"] for r in rows], dtype=float)
    ef = np.array([r["ef"] for r in rows], dtype=float)
    if how == "ratio_of_means":
        m = float(np.mean(base))
        return float(np.mean(hr) / m) if m > 0 else float("nan")
    if how == "median_ef":
        return float(np.median(ef))
    if how == "mean_ef":
        return float(np.mean(ef))
    raise ValueError(how)


def pooled_hit_recovery(rows_scores, k):
    """sum(hits recovered in top k) / sum(hits available). Reference: within_exp_lambdarank2.py:396."""
    tot = rec = 0
    for rel, ss in rows_scores:
        rel = np.asarray(rel, dtype=np.int64)
        nh = int(np.sum(rel == 3))
        if nh == 0:
            continue
        order = np.argsort(-np.asarray(ss, dtype=float), kind="stable")[:k]
        tot += nh
        rec += int(np.sum(rel[order] == 3))
    return rec / tot if tot else float("nan")
