"""Shuffled-lab control in the experiment-level metrics of the ladder (hit percentile, capture, rho), XGBoost seed 7 (the shuffled-lab folds LS7_0..3 exist for seed 7 only). Per experiment: drop = metric(RAND7) minus metric(rung); real-lab excess
= drop(LAB7) minus the mean of drop(LS7_k) over the four permutations k (pseudo-labs: experiments re-assigned at random, the real experiments-per-lab multiset kept); macro mean over experiments scored in every split; 95% bootstrap over the
real labs (labs resampled with replacement, experiments kept). Reads ../inputs, ../scores/xgboost; writes ../results/shuffled_lab_metrics.csv/.txt.   python3 -I -B shuffled_lab_rho.py"""
import os, sys, csv, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
import lab
from scipy.stats import rankdata, spearmanr
b = lab.load_bundle(); exp_ = b["exp_code"]; y_ = b["y"]; rel_ = b["rel_eval"]; labc = b["lab_code"]; SC = os.path.join(SHARED, "scores", "xgboost"); NB = 1000
def per_exp(v):
    out = {}
    for e in np.unique(exp_):
        ix = np.where(exp_ == e)[0]; n = ix.size; sc = v[ix]; h = rel_[ix] == 3
        if n < 8 or h.sum() == 0 or h.sum() == n or np.ptp(sc) == 0: continue
        k = max(1, math.ceil(0.10 * n)); c = np.sort(sc)[::-1][k - 1]; above = sc > c; tie = sc == c
        out[int(e)] = (int(labc[ix[0]]), (h[above].sum() + (k - above.sum()) / tie.sum() * h[tie].sum()) / h.sum(), (rankdata(sc) / n)[h].mean(), spearmanr(sc, y_[ix])[0])
    return out
SPL = ["RAND7", "LAB7", "LS7_0", "LS7_1", "LS7_2", "LS7_3"]; rows = []; txt = []; rng = np.random.default_rng(0)
for a in ("mse", "lam_B=6000"):
    PE = {s: per_exp(np.load(f"{SC}/{s}/{a}__seed7.npy")) for s in SPL}; ks = sorted(set.intersection(*[set(PE[s]) for s in SPL]))
    L = np.array([PE["RAND7"][e][0] for e in ks]); ul = np.unique(L); pos = np.searchsorted(ul, L)
    cnt = np.stack([np.bincount(rng.integers(0, ul.size, ul.size), minlength=ul.size) for _ in range(NB)])[:, pos].astype(float)
    for mi, mn in ((1, "cap10"), (2, "hitpct"), (3, "rho")):
        real = np.array([PE["RAND7"][e][mi] - PE["LAB7"][e][mi] for e in ks]); shuf = np.mean([[PE["RAND7"][e][mi] - PE[s][e][mi] for e in ks] for s in SPL[2:]], axis=0)
        for nm, d in (("real_lab_drop", real), ("shuffled_lab_drop_mean_of_4", shuf), ("real_minus_shuffled", real - shuf)):
            est = (cnt @ d) / cnt.sum(1); rows.append(dict(arm=a, metric=mn, quantity=nm, estimate=d.mean(), lo=np.percentile(est, 2.5), hi=np.percentile(est, 97.5), excludes_zero=int(np.percentile(est, 2.5) > 0 or np.percentile(est, 97.5) < 0), n_exp=len(ks), n_labs=ul.size, seed=7))
with open(os.path.join(OUT, "shuffled_lab_metrics.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: txt.append(f"{r['arm']:11s} {r['metric']:7s} {r['quantity']:30s} {r['estimate']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] n_exp {r['n_exp']}")
NOTES = ["Limits: (1) the interval resamples the 26 real labs but treats the four shuffled-lab splits as fixed; the excess of the real-lab drop over each single shuffle varies across the four (MSE rho: +.058, +.004, +.018, +.058; sd .028, so the standard error of their mean is about .014, about 40% of the +.034 estimate).",
         "(2) The real lab rung trains on 47-86% of rows and its largest test fold is 41% of rows; the shuffled-lab splits train on 55-80% with largest test folds of 22-34% (inputs/ladder7_fold_fractions.csv), so a training-volume difference favours a larger real-lab drop.",
         "(3) XGBoost only, seed 7 only (shuffled folds exist for seed 7). A shuffled-lab split still holds out whole experiments, so it is a control for lab grouping, not for chemistry distance."]
open(os.path.join(OUT, "shuffled_lab_metrics.txt"), "w").write("\n".join(txt + [""] + NOTES) + "\n"); print("\n".join(txt))
