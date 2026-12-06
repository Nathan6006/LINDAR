"""Within-hit paired comparison, XGBoost pooled MSE, seed 7, the final ladder folds.
Every row is a test row exactly once under every split, so every hit has a hit-percentile under RAND7, EXP7 and LAB7. Pair by hit: the same measurement of the same lipid in the same experiment, scored by a model that either had its
laboratory / experiment in training or did not. Difference = rung minus RAND7 (negative = worse when the group is held out). Weights: each experiment has total weight 1 (1/#hits) times the lab-bootstrap count of its lab (26 labs, 1,000 draws, rng 0),
so the all-hits estimate is the ladder's own macro hit-percentile drop with the sign reversed (a consistency check, asserted below).
  (A) all hits                       : hit percentile, LAB7 - RAND7 and EXP7 - RAND7.
  (B) hits whose identical count fingerprint (nearest-training similarity 1.0) is in the training set under BOTH splits compared.
  (C) the same two estimates by the fold's TRAINING share (rung fold with <70% / 70-80% / >=80% of rows in training; random trains on 71.4%), a partial look at the training-size confound: pairing does not remove it.
  (D) rho: not a per-hit quantity. Row-subset version: per experiment, Spearman of score against y over the rows in the subset (rows whose identical fingerprint is in training under both splits, hit or not), rung minus RAND7, experiments with >= 8 subset rows and non-constant scores,
      macro mean with the same lab bootstrap. The all-rows rho difference is the ladder's rho drop.
Writes results/within_hit_paired_estimates.csv, within_hit_paired_by_fold.csv, within_hit_paired_pairing.txt.   python3 -I -B within_hit_paired.py   (env WITHIN_NB, default 1000)"""
import os, sys, csv, math
import numpy as np
from scipy.stats import rankdata, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
import lab
NB = int(os.environ.get("WITHIN_NB", 1000)); RES = OUT; SC = os.path.join(SHARED, "scores", "xgboost"); PR = os.path.join(SHARED, "inputs", "profiles")
SPL = ["RAND7", "EXP7", "LAB7"]
b = lab.load_bundle(); expc = b["exp_code"]; y = b["y"]; rel = b["rel_eval"]; labc = b["lab_code"]; N = y.size
S = {p: np.load(f"{SC}/{p}/mse__seed7.npy").astype(np.float64) for p in SPL}; W = {p: np.load(f"{PR}/nn_tanimoto_{p}.npy").astype(np.float64) for p in SPL}
P = []; PT = []                                                                                    # pairing report lines
# ------------------------------------------------------------------ completeness of the pairing
for p in SPL:
    te = np.concatenate([t for _, t in lab.get_folds7(p)]); cnt = np.bincount(te, minlength=N)
    P.append(f"{p}: test folds cover {int((cnt == 1).sum())} of {N} rows exactly once; rows never tested {int((cnt == 0).sum())}; rows tested more than once {int((cnt > 1).sum())}; non-finite scores {int((~np.isfinite(S[p])).sum())}")
    assert (cnt == 1).all() and np.isfinite(S[p]).all(), f"pairing incomplete for {p}"
adm = [int(e) for e in np.unique(expc) if (expc == e).sum() >= 8 and 0 < (rel[expc == e] == 3).sum() < (expc == e).sum() and np.ptp(S["RAND7"][expc == e]) > 0]
alle = [int(e) for e in np.unique(expc)]; dropped = [e for e in alle if e not in adm]
for e in dropped:
    m = expc == e; P.append(f"experiment {e} not admissible (the ladder's rule, independent of the rung): n={int(m.sum())}, hits={int((rel[m] == 3).sum())}, RAND7 scores constant={bool(np.ptp(S['RAND7'][m]) == 0)}")
rows = np.where(np.isin(expc, adm))[0]; eid = np.searchsorted(np.array(adm), expc[rows]); NE = len(adm)
hit_loc = np.where(rel[rows] == 3)[0]; NH = hit_loc.size; hexp = eid[hit_loc]; nH = np.bincount(hexp, minlength=NE).astype(float)
P.append(f"admissible experiments {NE} of {len(alle)}; hits scored in every split {NH} (rel_eval==3 rows of those experiments); hits dropped for any split-dependent reason: 0 (the hit set and the experiment set do not depend on the split; the rule uses RAND7 only to test that scores are non-constant)")
labs = np.unique(labc[rows]); NL = labs.size; lidx = np.searchsorted(labs, labc[rows]); lidx_h = lidx[hit_loc]
lab_exp = np.array([labc[rows][eid == e][0] for e in range(NE)]); lidx_e = np.searchsorted(labs, lab_exp)
rng = np.random.default_rng(0); CNT = np.stack([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(NB)]).astype(float); CNT1 = np.ones(NL)
def wrank(v):
    r = np.zeros(rows.size)
    for e in range(NE):
        m = np.where(eid == e)[0]; r[m] = rankdata(v[rows][m]) / m.size
    return r
PCT = {p: wrank(S[p])[hit_loc] for p in SPL}
IDN = {p: W[p][rows] >= 0.99999 for p in SPL}                                                      # identical count fingerprint in training under that split (row level)
IDH = {p: IDN[p][hit_loc] for p in SPL}
def wmean(d, mask, c):
    w = (c[lidx_h] / nH[hexp]) * mask; return float((w * d).sum() / w.sum()) if w.sum() > 0 else np.nan
def ci(fn):
    pt = fn(CNT1); bt = np.array([fn(c) for c in CNT]); return pt, float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5)), int(np.isfinite(bt).sum())
# ------------------------------------------------------------------ consistency with the ladder
L = {(r["rung"], r["metric"]): float(r["value"]) for r in csv.DictReader(open(f"{LADDER}/ladder7_results.csv")) if r["arm"] == "mse"}
for p in SPL[1:]:
    est = wmean(PCT[p] - PCT["RAND7"], np.ones(NH), CNT1); ref = L[(p, "hitpct")] - L[("RAND7", "hitpct")]
    P.append(f"consistency: all-hits paired difference {p} - RAND7 = {est:+.6f}; ladder7_results macro difference {ref:+.6f}"); assert abs(est - ref) < 1e-9, "all-hits paired difference must equal the ladder drop"
# ------------------------------------------------------------------ estimates
OUT = []
def add(target, subset, metric, pt, lo, hi, n_hits, n_exp, note=""):
    OUT.append(dict(target=target, subset=subset, metric=metric, rung_minus_random=pt, lo=lo, hi=hi, excludes_zero=int(lo > 0 or hi < 0), n_hits=n_hits, n_experiments=n_exp, note=note, arm="mse", seed=7, n_draws=NB, weighting="experiment-equal x lab bootstrap"))
for tg in SPL[1:]:
    d = PCT[tg] - PCT["RAND7"]
    for nm, mask in (("all hits", np.ones(NH, bool)), ("hits with identical fingerprint in training under both splits", IDH["RAND7"] & IDH[tg])):
        pt, lo, hi, _ = ci(lambda c, d=d, mask=mask: wmean(d, mask, c)); add(tg, nm, "hit percentile", pt, lo, hi, int(mask.sum()), int(len(set(hexp[mask].tolist()))))
    for nm, mask in (("hits with identical fingerprint under RAND7 only (not under the rung)", IDH["RAND7"] & ~IDH[tg]), ("hits without an identical fingerprint under either split", ~IDH["RAND7"] & ~IDH[tg])):
        if mask.sum() >= 30:
            pt, lo, hi, _ = ci(lambda c, d=d, mask=mask: wmean(d, mask, c)); add(tg, nm, "hit percentile", pt, lo, hi, int(mask.sum()), int(len(set(hexp[mask].tolist()))), "context, not the identical-fingerprint subpopulation")
# rho: row level; the subset is defined on ROWS
def rho_pair(tg, rowmask, c):
    out = np.full(NE, np.nan)
    for e in range(NE):
        m = np.where((eid == e) & rowmask)[0]
        if m.size < 8: continue
        a = S[tg][rows][m]; r0 = S["RAND7"][rows][m]; yy = y[rows][m]
        if np.ptp(a) == 0 or np.ptp(r0) == 0 or np.ptp(yy) == 0: continue
        out[e] = spearmanr(a, yy)[0] - spearmanr(r0, yy)[0]
    ok = np.isfinite(out) & (c[lidx_e] > 0); wE = c[lidx_e][ok]; return float((wE * out[ok]).sum() / wE.sum()) if ok.any() else np.nan
for tg in SPL[1:]:
    for nm, rm in (("all rows", np.ones(rows.size, bool)), ("rows with identical fingerprint in training under both splits", IDN["RAND7"][...] & IDN[tg])):
        pt, lo, hi, _ = ci(lambda c, tg=tg, rm=rm: rho_pair(tg, rm, c)); nexp = int(sum(1 for e in range(NE) if ((eid == e) & rm).sum() >= 8))
        add(tg, nm, "rho (row-subset version)", pt, lo, hi, int(rm.sum()), nexp, "n_hits column = rows")
with open(f"{RES}/within_hit_paired_estimates.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(OUT[0])); w.writeheader(); w.writerows(OUT)
# ------------------------------------------------------------------ by training share of the rung fold (training-size confound, partial)
FR = []; fold_of = {}
for p in SPL[1:]:
    f = np.full(N, -1); ts = {}
    for k, (tr, te) in enumerate(lab.get_folds7(p)): f[te] = k; ts[k] = len(tr) / N
    fold_of[p] = (f[rows][hit_loc], ts)
for tg in SPL[1:]:
    f_h, ts = fold_of[tg]; d = PCT[tg] - PCT["RAND7"]; share = np.array([ts[k] for k in f_h])
    for nm, m in (("training share < 0.70", share < 0.70), ("0.70 <= training share < 0.80", (share >= 0.70) & (share < 0.80)), ("training share >= 0.80", share >= 0.80)):
        for sub, mm in (("all hits", m), ("identical fingerprint under both", m & IDH["RAND7"] & IDH[tg])):
            if mm.sum() < 30: continue
            pt, lo, hi, nok = ci(lambda c, d=d, mm=mm: wmean(d, mm, c))
            FR.append(dict(target=tg, training_share_stratum=nm, subset=sub, rung_minus_random_hit_pct=pt, lo=lo, hi=hi, n_hits=int(mm.sum()), n_experiments=int(len(set(hexp[mm].tolist()))), n_labs=int(len(set(lidx_h[mm].tolist()))), folds=",".join(str(k) for k in sorted(set(f_h[mm].tolist()))), fold_train_shares=",".join(f"{ts[k]:.3f}" for k in sorted(set(f_h[mm].tolist()))), valid_draws=nok))
with open(f"{RES}/within_hit_paired_by_fold.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(FR[0])); w.writeheader(); w.writerows(FR)
P.append(f"RAND7 training share: {len(lab.get_folds7('RAND7')[0][0]) / N:.3f}; EXP7 fold shares " + ", ".join(f"{fold_of['EXP7'][1][k]:.3f}" for k in range(7)) + "; LAB7 fold shares " + ", ".join(f"{fold_of['LAB7'][1][k]:.3f}" for k in range(7)))
open(f"{RES}/within_hit_paired_pairing.txt", "w").write("\n".join(P) + "\n"); print("\n".join(P))
for r in OUT: print(f"{r['target']} | {r['metric']:24s} | {r['subset'][:62]:62s} | {r['rung_minus_random']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] n_hits/rows {r['n_hits']} exp {r['n_experiments']}")
for r in FR: print(f"{r['target']} | {r['training_share_stratum']:30s} | {r['subset']:32s} | {r['rung_minus_random_hit_pct']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] hits {r['n_hits']} exp {r['n_experiments']} labs {r['n_labs']} folds {r['folds']}")
