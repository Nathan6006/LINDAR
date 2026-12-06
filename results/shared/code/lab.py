"""Shared library for the generalization analyses: row bundle, fold protocols, hit label and metrics.

Reads `../inputs/analysis_bundle.npz` (a slim row table: row, experiment, laboratory, publication group, unique-lipid index, z-scored value,
hit flag) and the fold files in `../inputs/`. The seven-fold block (`PROTOCOLS7`), the within-experiment metrics and the hit label are what
the ladder, matched-chemistry and sensitivity scripts import. The model-fitting and featurization code further down is retained from the
original module and is not exercised here: no model is fitted in this repository (the cached per-fold predictions are in `../scores/`).

HIT LABEL (evaluation): the top 10% of an experiment's rows by value. METRICS per experiment: within-experiment Spearman rho between score and
value, hit percentile (mean within-experiment score percentile of the true hits) and capture at 10% (share of hits inside the top-10% of scores).
"""
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import duet_metrics as D  # noqa: E402  (read-only import)

BUNDLE = os.environ.get("LAB_BUNDLE", os.path.join(HERE, "..", "inputs", "analysis_bundle.npz"))   # slim bundle (no fingerprints)
CACHE = os.path.join(HERE, "..", "inputs")                                   # fold files live in inputs/

XGB_PARAMS = dict(max_depth=6, eta=0.05, subsample=0.8, colsample_bytree=0.5,
                  min_child_weight=5, reg_lambda=1.0, nthread=8, seed=42)
N_ROUNDS = 300
HESS_FLOOR = 1e-6
ECFP_MIN_SUPPORT = 20


# ------------------------------------------------------------------ data
def load_bundle(path=BUNDLE):
    z = np.load(path, allow_pickle=True)
    b = {k: z[k] for k in z.files}
    b["exp_names"] = list(b["exp_names"])
    b["lab_names"] = list(b["lab_names"])
    b["rel_eval"] = _rel_eval(b)
    return b


def _rel_eval(b):
    """HIT LABEL USED FOR EVALUATION: a hit = the top 10% of an experiment's rows by value (>= 1 row; ties at the cut can add rows), a size-proportional definition
    (the reference rule `rel_duet` is top n/30 capped at 10 rows, which shrinks to 0.09% of rows in the largest experiments). rel==3 marks hits, as everywhere downstream. TRAINING reads
    `rel_duet`, so no fitted model changes. LAB_HIT=duet restores the reference rule for evaluation. Experiments below 8 rows or with a constant label get 0 (inadmissible), as in add_rel_duet."""
    if os.environ.get("LAB_HIT", "top10") == "duet":
        return b["rel_duet"]
    rel = np.zeros(b["y"].size, dtype=np.int64)
    for e in np.unique(b["exp_code"]):
        ix = np.where(b["exp_code"] == e)[0]; v = b["y"][ix]
        if v.size < 8 or np.allclose(v, v[0]): continue
        rel[ix] = D.label_rel_duet(v, q_mid=0.90, hit_frac=0.10, hit_cap=None)
    return rel


def split_eho(exp_ids, n_folds=4, min_test=8):
    exp_ids = np.asarray(exp_ids)
    counts = {e: int((exp_ids == e).sum()) for e in sorted(set(exp_ids.tolist()))}
    uniq = sorted(counts, key=lambda e: (-counts[e], e))
    load_ = [0] * n_folds
    assign = {}
    for e in uniq:
        f = int(np.argmin(load_))
        assign[e] = f
        load_[f] += counts[e]
    folds = []
    for f in range(n_folds):
        members = [e for e, g in assign.items() if g == f]
        te = np.where(np.isin(exp_ids, members))[0]
        if te.size < min_test:
            continue
        folds.append((np.where(~np.isin(exp_ids, members))[0], te))
    return folds


def split_lolo(labs, min_test=8):
    labs = np.asarray(labs)
    out = []
    for L in sorted(set(labs.tolist())):
        te = np.where(labs == L)[0]
        if te.size < min_test:
            continue
        out.append((np.where(labs != L)[0], te))
    return out


CHEM_PROTOCOLS = ("RAND5", "MOL5", "BUT60", "BUT70")   # chemistry rungs
R21_CHEM = ("BUT50", "HEAD30", "HEAD50", "TAIL60")      # matched-chemistry hold-outs
R21_SHUF = ("LSHF0", "LSHF1", "LSHF2", "LSHF3")         # shuffled-lab controls: leave-one-PSEUDO-lab-out, experiments re-assigned at random
P7_CHEM = ("RAND7", "MOL7", "BUT50_7", "BUT60_7", "BUT70_7", "HEAD30_7", "HEAD50_7", "TAIL60_7")
P7_MAIN = P7_CHEM + ("EXP7", "PUB7", "LAB7")
P7_SHUF = ("LS7_0", "LS7_1", "LS7_2", "LS7_3")      # shuffled-lab controls: experiments re-assigned at random to pseudo-labs that keep the real multiset of EXPERIMENTS per lab (row sizes differ from the real labs; r21_folds.npz lab_LSHF<k>)
PROTOCOLS7 = P7_MAIN + P7_SHUF
ALL_PROTOCOLS = ("EHO4", "LOLO") + CHEM_PROTOCOLS + R21_CHEM + R21_SHUF + ("LOPO", "EXP5", "PUB5", "LAB5") + PROTOCOLS7   # LOPO: leave one PUBLICATION out; EXP5/PUB5/LAB5: 5-fold grouped by experiment / publication / lab, row-balanced (matched-training-size ladder)


def split_chem(protocol):
    z = np.load(os.path.join(CACHE, "r21_folds.npz" if protocol in R21_CHEM else "chem_folds.npz"))
    f = z[f"fold_{protocol}"]
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(int(f.max()) + 1)]


# ---- ladder-7 protocols: seven group-disjoint folds per rung; test = fold k, VALIDATION = one whole other fold (closest to 1/7 of the rows), train = the other
# five folds. XGBoost arms fit on `train` only (no early stopping); LiON / AGILE select epochs on the validation fold. get_folds() returns (train, test); get_val7() the validation rows.


def _f7():
    return np.load(os.path.join(CACHE, "folds7.npz"))


def folds7_signature():
    """md5 over the CONTENT of every array in folds7.npz (not the zip bytes), so regenerating identical folds keeps the signature and any change to a fold, group, validation choice or run order changes it.
    The per-fold score caches of the published models carry it, so a cache from other folds is never reused."""
    import hashlib
    z = _f7(); h = hashlib.md5()
    for k in sorted(z.files): h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


def folds7_info(protocol):
    z = _f7()
    return dict(fold=z[f"fold_{protocol}"].astype(int), group=z[f"group_{protocol}"], val=z[f"val_{protocol}"].astype(int), order=z[f"order_{protocol}"].astype(int))


def get_folds7(protocol):
    d = folds7_info(protocol); f = d["fold"]
    return [(np.where((f != k) & (f != d["val"][k]))[0], np.where(f == k)[0]) for k in range(int(f.max()) + 1)]


def get_val7(protocol, fi):
    d = folds7_info(protocol)
    return np.where(d["fold"] == d["val"][fi])[0]


def check_fold7(protocol, fi, tr, va, te):
    """Refuse a leaking fold: train / validation / test must be disjoint ROW sets AND disjoint GROUP sets at the rung's own level (row for RAND7, molecule for MOL7, Butina cluster, head / tail cluster,
    experiment, publication, lab, pseudo-lab); validation must be a whole fold; no row outside the three roles may be needed."""
    d = folds7_info(protocol); g = d["group"]
    for a, bb, nm in ((tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")):
        assert np.intersect1d(a, bb).size == 0, f"{protocol} fold {fi}: row overlap {nm}"
        assert np.intersect1d(np.unique(g[a]), np.unique(g[bb])).size == 0, f"{protocol} fold {fi}: GROUP overlap {nm} (leak at the rung's own level)"
    assert va.size and te.size and tr.size, f"{protocol} fold {fi}: empty role"
    assert np.array_equal(np.sort(va), np.where(d["fold"] == d["val"][fi])[0]), f"{protocol} fold {fi}: validation is not the designated whole fold"


def get_folds(b, protocol):
    if protocol in PROTOCOLS7:
        return get_folds7(protocol)
    if protocol in ("EXP5", "PUB5", "LAB5"):          # 5 folds of whole groups, greedy largest-first assignment to the least-loaded fold (same rule as split_eho)
        g = {"EXP5": b["exp_code"], "PUB5": None, "LAB5": b["lab_code"]}[protocol]
        if g is None: g = np.load(os.path.join(CACHE, "lopo_groups.npy"))
        return split_eho(g, n_folds=5)
    if protocol == "LOPO":
        return split_lolo(np.load(os.path.join(CACHE, "lopo_groups.npy")))
    if protocol in CHEM_PROTOCOLS or protocol in R21_CHEM:
        return split_chem(protocol)
    if protocol in R21_SHUF:
        return split_lolo(np.load(os.path.join(CACHE, "r21_folds.npz"))["lab_" + protocol])
    return split_eho(b["exp_code"]) if protocol == "EHO4" else split_lolo(b["lab_code"])


# ------------------------------------------------------------------ features
_CTX2 = ("Dose_ug_nucleicacid", "IL_to_nucleicacid_massratio", "IL_molratio",
         "HL_molratio", "CHL_molratio", "PEG_molratio")


def context_idx(b, ncols, level=1):
    """Absolute column indices of experiment-context columns in a design matrix whose LAST
    57 columns are `hand`. level 1: Model_type_* / Cargo_type_* one-hots (the experiment's
    identity written as columns); level 2: also dose, nucleic-acid ratio and the 4 molar ratios."""
    names = [str(n) for n in b["hand_names"]]
    off = ncols - len(names)
    out = [off + i for i, n in enumerate(names)
           if n.startswith(("Model_type_", "Cargo_type_")) or (level == 2 and n in _CTX2)]
    return np.array(out, dtype=int)


def _center_by_experiment(X, exp):
    """Fixed-effects transform: subtract each experiment's own column mean. Uses the
    experiment's own rows only (no labels, no other experiment), so it is the same for a
    held-out experiment as for a training one. Columns constant inside an experiment -> 0."""
    from scipy import sparse
    _, inv = np.unique(exp, return_inverse=True)
    E = sparse.csr_matrix((np.ones(inv.size), (np.arange(inv.size), inv)))
    cnt = np.asarray(E.sum(0)).ravel()
    M = (E.T @ X.astype(np.float64)) / cnt[:, None]
    return (X - M[inv].astype(np.float32)).astype(np.float32)


def fold_features(b, rep, protocol, fi, tr):
    """Design matrix for one fold, cached on disk (the PCA costs ~a fit).
    `<rep>_ec` = within-experiment-centred features, `<rep>_ecat` = [raw, centred]."""
    if rep.endswith("_gc"):                  # reduced context: the 31 Model_type_/Cargo_type_ one-hots -> 10 grouped columns (context_groups.py)
        import context_groups as CG
        X0 = fold_features(b, rep[:-3], protocol, fi, tr)
        drop = context_idx(b, X0.shape[1], 1)
        keep = np.setdiff1d(np.arange(X0.shape[1]), drop)
        hand_off = X0.shape[1] - len(b["hand_names"])
        G_ = CG.group_columns(X0[:, hand_off:], b["hand_names"])
        return np.ascontiguousarray(np.hstack([X0[:, keep], G_]))
    for suf in ("_nc2", "_nc"):
        if rep.endswith(suf):
            X0 = fold_features(b, rep[:-len(suf)], protocol, fi, tr)
            drop = context_idx(b, X0.shape[1], 2 if suf == "_nc2" else 1)
            keep = np.setdiff1d(np.arange(X0.shape[1]), drop)
            return np.ascontiguousarray(X0[:, keep])
    for suf in ("_ecat", "_ec"):
        if rep.endswith(suf):
            X0 = fold_features(b, rep[:-len(suf)], protocol, fi, tr)
            Xc = _center_by_experiment(X0, b["exp_code"])
            return Xc if suf == "_ec" else np.hstack([X0, Xc])
    import re as _re
    mm = _re.search(r"_(s|r|p|h)(\d*)$", rep)
    if mm:                       # capacity ladder: _sK bits in >=K TRAINING labs; _rK random control
        base = rep[:mm.start()]  # with the same count; _pK first K PCA comps per block; _h hand columns only
        X0 = fold_features(b, base, protocol, fi, tr)
        nh = len(b["hand_names"]); nf = X0.shape[1] - nh
        kind, k = mm.group(1), int(mm.group(2) or 0)
        if base.startswith("morgan"):
            if kind == "h":
                keep = np.arange(nf, X0.shape[1])
            else:
                labs = b["lab_code"][tr]; present = X0[tr][:, :nf] > 0
                sup = np.zeros(nf, dtype=int)
                for l in np.unique(labs):
                    sup += present[labs == l].any(0)
                if kind == "s":
                    cols = np.where(sup >= k)[0]
                else:
                    n_keep = int((sup >= k).sum())
                    cols = np.sort(np.random.default_rng(12345 + k).choice(np.where(sup >= 1)[0], n_keep, replace=False))
                keep = np.concatenate([cols, np.arange(nf, X0.shape[1])])
        else:
            keep = np.arange(128, X0.shape[1]) if kind == "h" else np.concatenate(
                [np.arange(k), 64 + np.arange(k), np.arange(128, X0.shape[1])])
        return np.ascontiguousarray(X0[:, keep])
    os.makedirs(CACHE, exist_ok=True)
    # morgan has no fold-fitted step, so ONE matrix serves every fold and protocol
    path = os.path.join(CACHE, "X_morgan.npy" if rep == "morgan"
                        else f"X_{rep}_{protocol}_{fi}.npy")
    if os.path.exists(path):
        return np.load(path)
    u = b["uidx"]
    if rep == "morgan":
        sup = (b["ecfp_u"] > 0).sum(0)
        cols = np.where(sup >= ECFP_MIN_SUPPORT)[0]
        X = np.hstack([b["ecfp_u"][:, cols][u].astype(np.float32), b["hand"]])
    elif rep == "molclr_pca64":
        from sklearn.decomposition import PCA
        parts = []
        for name in ("molclr_u", "molgpka_u"):
            A = b[name][u]
            p = PCA(n_components=64, random_state=0).fit(A[tr])
            parts.append(p.transform(A).astype(np.float32))
        parts.append(b["hand"])
        X = np.hstack(parts)
    else:
        raise ValueError(rep)
    X = X.astype(np.float32)
    tmp = path + f".tmp{os.getpid()}.npy"
    np.save(tmp, X)
    os.replace(tmp, path)          # atomic: parallel workers never read a partial file
    return X


# ------------------------------------------------------------------ metrics
def evaluate(scores, b, y_col="y"):
    """All metrics for ONE score vector (NaN rows = never held out)."""
    rel, exp, y = b["rel_eval"], b["exp_code"], b[y_col]
    idx = np.where(np.isfinite(scores))[0]
    rows, _ = D.per_experiment_rows(scores, rel, exp, idx, 10, min_n=8)
    ref = {str(c) for c in np.unique(exp[b["del_mask"]]).tolist()}
    r28 = [r for r in rows if r["experiment"] in ref]
    out = {"ef63": D.aggregate(rows, "ratio_of_means"),
           "mef63": D.aggregate(rows, "mean_ef"), "n63": len(rows),
           "ef28": D.aggregate(r28, "ratio_of_means"),
           "mef28": D.aggregate(r28, "mean_ef"), "n28": len(r28)}
    rho, hp, tz = [], [], []
    for e in np.unique(exp[idx]):
        sel = idx[exp[idx] == e]
        if sel.size < 8 or np.ptp(y[sel]) == 0:
            continue
        s = scores[sel]
        if np.ptp(s) == 0:
            continue
        rho.append(spearmanr(s, y[sel])[0])
        tz.append(y[sel][np.argsort(-s, kind='stable')[:10]].mean())
        h = rel[sel] == 3
        if h.any():
            pct = rankdata(s) / s.size
            hp.append(pct[h].mean())
    out["rho"] = float(np.mean(rho))
    out["hitpct"] = float(np.mean(hp))
    out["topz"] = float(np.mean(tz))
    out.update(_extended(scores, b, idx, rows))
    return out, rows


def _extended(scores, b, idx, rows10):
    """DUET-style extras: EF@3/@5 and EF@k_e (k = 10% of n, 5..50), NDCG@10 and NDCG@k_e
    (gain 2^rel-1 as in the reference's random-baseline selftest), pooled hit recovery
    @3/@5/@10, and `labef` = mean over laboratories of the per-lab ratio-of-means EF@10
    (a lab-balanced EF: every lab counts once, however many experiments it ran)."""
    rel, exp, lab_c = b["rel_eval"], b["exp_code"], b["lab_code"]
    out = {}
    for tag, k in (("3", 3), ("5", 5), ("e", "frac")):
        r, _ = D.per_experiment_rows(scores, rel, exp, idx, k, min_n=8)
        out["ef" + tag] = D.aggregate(r, "ratio_of_means")
    for tag, k in (("10", 10), ("e", "frac")):
        vals = []
        for e in np.unique(exp[idx]):
            sel = idx[exp[idx] == e]
            r = rel[sel].astype(int)
            if sel.size < 8 or not np.any(r == 3) or np.unique(r).size < 2:
                continue
            kk = D.resolve_k(k, sel.size)
            g = 2.0 ** r - 1.0
            disc = 1.0 / np.log2(np.arange(2, kk + 2))
            order = np.argsort(-scores[sel], kind="stable")[:kk]
            ideal = np.sort(g)[::-1][:kk]
            vals.append(float((g[order] * disc).sum() / (ideal * disc).sum()))
        out["ndcg" + tag] = float(np.mean(vals))
    for k in (3, 5, 10):
        out[f"hrec{k}"] = D.pooled_hit_recovery(
            [(rel[idx[exp[idx] == e]], scores[idx[exp[idx] == e]])
             for e in np.unique(exp[idx]) if (exp[idx] == e).sum() >= 8
             and np.any(rel[idx[exp[idx] == e]] == 3)], k)
    num = den = 0.0                                   # ef63t: ef63 with the top-10 ties averaged exactly
    for e in np.unique(exp[idx]):
        sel = idx[exp[idx] == e]; h = rel[sel] == 3
        if sel.size < 8 or not h.any() or np.unique(rel[sel]).size < 2:
            continue
        k = min(10, sel.size); sc = scores[sel]; thr = np.sort(sc)[::-1][k - 1]
        above = sc > thr; tie = sc == thr
        num += (h[above].sum() + (k - above.sum()) * h[tie].sum() / tie.sum()) / k; den += h.mean()
    out["ef63t"] = float(num / den)
    per_lab = {}
    for r in rows10:
        c = int(r["experiment"]); l = int(lab_c[exp == c][0])
        per_lab.setdefault(l, []).append((r["hit_rate"], r["base"]))
    out["labef"] = float(np.mean([np.mean([h for h, _ in v]) / np.mean([bb for _, bb in v])
                                  for v in per_lab.values()]))
    return out


def per_exp_vectors(scores, b):
    """(experiment_code, lab_code, hit_rate, base, n) per admissible experiment, for
    the paired laboratory bootstrap."""
    rel, exp, lab = b["rel_eval"], b["exp_code"], b["lab_code"]
    idx = np.where(np.isfinite(scores))[0]
    rows, _ = D.per_experiment_rows(scores, rel, exp, idx, 10, min_n=8)
    out = []
    y = b["y"]
    for r in rows:
        c = int(r["experiment"])
        sel = idx[exp[idx] == c]
        s = scores[sel]; h = rel[sel] == 3
        hp = float((rankdata(s) / s.size)[h].mean())
        rh = float(spearmanr(s, y[sel])[0]) if np.ptp(s) > 0 and np.ptp(y[sel]) > 0 else 0.0
        kk = 10; g = 2.0 ** rel[sel].astype(int) - 1.0
        disc = 1.0 / np.log2(np.arange(2, min(kk, sel.size) + 2))
        top = np.argsort(-s, kind="stable")[:kk]
        nd = float((g[top] * disc[:top.size]).sum() / (np.sort(g)[::-1][:kk] * disc[:top.size]).sum())
        out.append((c, int(lab[exp == c][0]), r["hit_rate"], r["base"], r["n"], hp, rh, nd))
    return np.array(out, dtype=float)
