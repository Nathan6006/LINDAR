"""Cross-validation splits over corpus rows (verbatim from the evaluation harness; no model fitting here)."""
import numpy as np


def split_random(exp_ids, n_folds=5, seed=42):
    """Random k-fold over ROWS -- the optimistic protocol the paper argues against."""
    rng = np.random.default_rng(seed)
    n = len(exp_ids)
    fold = rng.integers(0, n_folds, size=n)
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_folds)]


def split_loso(exp_ids, min_test=8):
    """Leave-one-SOURCE-out: hold out one Experiment_ID entirely."""
    exp_ids = np.asarray(exp_ids)
    out = []
    for e in sorted(set(exp_ids)):
        te = np.where(exp_ids == e)[0]
        if te.size < min_test:
            continue
        out.append((np.where(exp_ids != e)[0], te))
    return out


def split_lolo(exp_ids, labs, min_test=8):
    """Leave-one-LAB-out: strictly harder than LOSO and does not leak same-lab pairs."""
    exp_ids = np.asarray(exp_ids); labs = np.asarray(labs)
    out = []
    for L in sorted(set(labs)):
        te = np.where(labs == L)[0]
        if te.size < min_test:
            continue
        out.append((np.where(labs != L)[0], te))
    return out
