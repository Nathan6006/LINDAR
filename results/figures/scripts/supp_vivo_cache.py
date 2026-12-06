"""Cache for the supplementary IN VIVO figure: in vivo corpus only (6,375 rows, 50 experiments, 25 laboratories, 2,178 lipids), seed 7, arms found in scores/in_vivo/<rung>/<arm>__seed7.npy
(XGBoost pooled MSE `mse`; LiON `pub_lion`; AGILE + Mordred `pub_agile_mordred`; no lam anywhere).
FORCED DEVIATIONS from the in vitro ladder (written into every row's note): (1) own folds: rungs RAND7 / MOL7 / BUT70_7 (Butina 0.7 re-clustered over the 2,178 in vivo lipids: 202 clusters) / EXP7 are seven-fold, the laboratory rung is
LEAVE-ONE-LAB-OUT over the 25 labs (the largest lab holds 58.3% of the rows and 9 of the 50 experiments, the largest experiment 54.7% and sits alone in one EXP7 fold with 37.7% of the rows left for training); (2) own context encoding: 18 grouped columns
(organ / cell-subset of the readout, route, cargo, mouse strain; context_groups.py of the in vivo lab) + the 6 formulation/dose columns replace the 10 grouped cell-line / cargo columns; same recipes, hyper-parameters, seed and validation protocol otherwise
(early stopping on a whole validation fold for the ladder-style rungs; whole training experiments, ~10% of them, for LOLO).
Metrics per experiment: within-experiment Spearman rho (primary), hit percentile, capture@10% (expected value under random tie-breaking); hit = top 10% of an experiment's rows; macro mean over scored experiments (ladder rule: n >= 8, some but not all rows hits,
non-constant scores), each experiment weight 1; 95% bootstrap over laboratories (1,000 draws, rng 0, same resample for paired differences). Blocks (cache layout of figures/scripts/fig3_ladder_data.csv: block,arm,metric,rung_or_step,value,lo95,hi95,n,note):
  levels (higher is better) and drop (RAND7 minus rung, paired over the same experiments; POSITIVE = worse than random, the Result 4 convention), each for: all scored experiments; experiments with >= 20 rows; excluding the largest experiment; excluding the largest laboratory
  (the last two are the 'pinned training' view. For EXP7 and for the largest laboratory under LOLO this equals pinning: in every fold except the one that tests the giant group it is already in training. It does NOT apply to RAND7, MOL7 and BUT70_7, where the giant's rows are tested in every fold, and under LOLO excluding the largest EXPERIMENT leaves its lab's other experiments tested in a fold that lacks the whole lab: for those rungs the views are plain evaluation-set exclusions.)
n = scored experiments in the cell. Experiments with constant scores under any arm or rung (identical inputs) are excluded from every cell (listed in the printout and in the report). Exits non-zero on a missing or duplicated cell, a partially present arm, or lam.   python3 -I -B supp_vivo_cache.py   -> results/supp_vivo_data.csv"""
import os, sys, csv, math, glob
import numpy as np
from scipy.stats import rankdata, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); RROOT = os.path.dirname(os.path.dirname(HERE))   # results/
G = os.path.join(RROOT, "shared"); FIG = os.path.join(RROOT, "figures", "outputs"); sys.path.insert(0, os.path.join(G, "code"))
RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LOLO"]; DEEP_NO_RUNGS = {"LOLO"}   # no leave-one-lab-out for the deep-model arms in vivo (not reported); XGBoost keeps LOLO
METS = ["rho", "hitpct", "cap10"]; NB = 1000; REF = "RAND7"
ARM_NOTE = {"mse": "XGBoost baseline: count-Morgan bits present in >= 20 lipids + 20 structure descriptors + 6 formulation/dose + 18 grouped in vivo context columns",
            "pub_lion": "LiON recipe: molecular graph + chemprop count-Morgan + the 24 non-structure columns (6 formulation/dose + 18 grouped in vivo context, chemprop-standardised)",
            "pub_agile_mordred": "AGILE: pretrained graph encoder + 813 Mordred descriptors + the 24 non-structure columns"}
z = np.load(f"{G}/inputs/in_vivo/analysis_bundle_vivo.npz"); y_ = z["y"]; exp_ = z["exp_code"]; labc = z["lab_code"]; rel_ = z["rel_eval"]; N = y_.size
def rungs_of(a): return [r for r in RUNGS if not (a != "mse" and r in DEEP_NO_RUNGS)]
ARMS = [a for a in ARM_NOTE if any(os.path.exists(f"{G}/scores/in_vivo/{r}/{a}__seed7.npy") for r in rungs_of(a))]
if "mse" not in ARMS: sys.exit("no mse vectors in scores/in_vivo")
for a in ARMS:
    for r in rungs_of(a):
        if not os.path.exists(f"{G}/scores/in_vivo/{r}/{a}__seed7.npy"): sys.exit(f"arm {a} is present for some rungs but missing for {r}")
if any("lam" in a for a in ARMS): sys.exit("lam must not enter the cache")
V = {(a, r): np.load(f"{G}/scores/in_vivo/{r}/{a}__seed7.npy").astype(np.float64) for a in ARMS for r in rungs_of(a)}
for k, v in V.items():
    if v.shape != (N,) or not np.isfinite(v).all(): sys.exit(f"{k}: bad score vector (shape {v.shape}, non-finite {int((~np.isfinite(v)).sum())})")
CONST_TOL = 1e-5                                                   # a score vector whose within-experiment range is below this is constant (identical inputs; AGILE differs from a constant only by ~1e-7 float noise)
CONST_EXP = sorted({int(e) for v in V.values() for e in np.unique(exp_) if (exp_ == e).sum() >= 8 and np.ptp(v[exp_ == e]) < CONST_TOL})      # EXCLUDED FROM EVERY CELL: no model can rank an experiment whose rows have identical inputs, and which arm happens to output exact constants must not change the experiment set (independent review F1)
def per_exp(v, allow_const=False):                                  # allow_const: a scrambled-target control may output one constant (null model, ties = chance), as in the ladder
    out = {}
    for e in np.unique(exp_):
        if int(e) in CONST_EXP: continue
        ix = np.where(exp_ == e)[0]; n = ix.size; sc = v[ix]; h = rel_[ix] == 3
        if n < 8 or h.sum() == 0 or h.sum() == n or (np.ptp(sc) == 0 and not allow_const): continue
        k = max(1, math.ceil(0.10 * n)); c = np.sort(sc)[::-1][k - 1]; above = sc > c; tie = sc == c
        cap = (h[above].sum() + (k - above.sum()) / tie.sum() * h[tie].sum()) / h.sum()
        out[int(e)] = (int(labc[ix[0]]), n, np.array([(0.0 if np.ptp(sc) == 0 else spearmanr(sc, y_[ix])[0]), (rankdata(sc) / n)[h].mean(), cap]))
    return out
PE = {k: per_exp(v) for k, v in V.items()}
CTRL = {}                                                          # scrambled-target controls: EXP7 only, all seven folds (training targets permuted inside each training experiment)
for a in ARMS:
    f = f"{G}/scores/in_vivo/EXP7/{a}_scr__seed7.npy"
    if a != "mse":
        if not os.path.exists(f): sys.exit(f"missing control vector {f}")
        cv = np.load(f).astype(np.float64)
        if cv.shape != (N,) or not np.isfinite(cv).all(): sys.exit(f"{f}: bad control vector")
        CTRL[a] = per_exp(cv, allow_const=True)
nrows = {int(e): int((exp_ == e).sum()) for e in np.unique(exp_)}; giant_e = max(nrows, key=nrows.get); giant_l = int(np.bincount(labc).argmax()); giant_l_exps = {int(e) for e in np.unique(exp_[labc == giant_l])}
VIEWS = [("", "all scored experiments", lambda e: True), (", experiments >= 20 rows", "experiments with >= 20 rows only", lambda e: nrows[e] >= 20),
         (", excluding the largest experiment", f"largest experiment (experiment code {giant_e}, {nrows[giant_e]} rows) excluded from scoring", lambda e: e != giant_e),
         (", excluding the largest laboratory", f"largest laboratory ({len(giant_l_exps)} experiments) excluded from scoring", lambda e: e not in giant_l_exps)]
def boot(ks, fn, labs_of):
    ul = np.unique(labs_of); pos = np.searchsorted(ul, labs_of); rng = np.random.default_rng(0)
    cnt = np.stack([np.bincount(rng.integers(0, ul.size, ul.size), minlength=ul.size) for _ in range(NB)])[:, pos].astype(float)
    d = fn(ks); est = (cnt @ d) / cnt.sum(1)[:, None]; return d.mean(0), np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0), ul.size
SIGN_L = "level, higher is better; chance rho 0; for random scores hit percentile ~.50 and capture ~.10 (slightly above in small experiments: k = ceil(10% of rows) gives about .52 and .116 here)"; SIGN_D = "drop = RAND7 level minus rung level, paired over the same experiments; POSITIVE = worse than the random-split rung (Result 4 convention)"
DEV = "in vivo corpus only; forced deviations: own folds (RAND7/MOL7/BUT70_7/EXP7 seven-fold, laboratory rung = leave-one-lab-out over 25 labs) and own context encoding (18 grouped organ/route/cargo/strain columns + 6 formulation); "
rows = []
for suf, vdesc, keep in VIEWS:
    for a in ARMS:
        for r in rungs_of(a):
            ks = sorted(e for e in PE[(a, r)] if e in PE[(a, REF)] and keep(e)); full = sorted(e for e in PE[(a, REF)] if keep(e))
            labs_of = np.array([PE[(a, REF)][e][0] for e in ks])
            lev = boot(ks, lambda k, a=a, r=r: np.array([PE[(a, r)][e][2] for e in k]), labs_of); drp = boot(ks, lambda k, a=a, r=r: np.array([PE[(a, REF)][e][2] - PE[(a, r)][e][2] for e in k]), labs_of)
            note = DEV + f"{ARM_NOTE[a]}; seed 7; {vdesc}; {lev[3]} laboratories in the bootstrap; " + ("" if len(ks) == len(full) else f"{len(ks)} of {len(full)} experiments scored in this cell; ")
            for j, m in enumerate(METS):
                rows.append(dict(block=f"in vivo levels{suf}", arm=a, metric=m, rung_or_step=r, value=lev[0][j], lo95=lev[1][j], hi95=lev[2][j], n=len(ks), note=note + SIGN_L))
                if r != REF: rows.append(dict(block=f"in vivo drop{suf}", arm=a, metric=m, rung_or_step=r, value=drp[0][j], lo95=drp[1][j], hi95=drp[2][j], n=len(ks), note=note + SIGN_D))
# paired difference between rung 3 and rung 4 (Butina 0.7 minus whole experiment), same experiments, same lab resample: positive = whole experiment is harsher; and the analytic chance levels of random scores in THESE experiments
for a in ARMS:
    ks = sorted(e for e in PE[(a, "BUT70_7")] if e in PE[(a, "EXP7")]); labs_of = np.array([PE[(a, "BUT70_7")][e][0] for e in ks])
    dd = boot(ks, lambda k, a=a: np.array([PE[(a, "BUT70_7")][e][2] - PE[(a, "EXP7")][e][2] for e in k]), labs_of)
    for j, m in enumerate(METS): rows.append(dict(block="in vivo paired rung difference", arm=a, metric=m, rung_or_step="BUT70_7 minus EXP7", value=dd[0][j], lo95=dd[1][j], hi95=dd[2][j], n=len(ks), note=DEV + f"{ARM_NOTE[a]}; seed 7; level(Butina 0.7) minus level(whole experiment), paired over the same experiments and lab resample; POSITIVE = whole experiment harsher than Butina 0.7, NEGATIVE = Butina 0.7 harsher (non-monotone ladder); an interval that includes 0 means the two rungs are not distinguishable"))
_ks = sorted(PE[("mse", "RAND7")]); _n = np.array([PE[("mse", "RAND7")][e][1] for e in _ks], float); _k = np.ceil(0.10 * _n)
_chance = {"rho": 0.0, "hitpct": float(np.mean((_n + 1) / (2 * _n))), "cap10": float(np.mean(_k / _n))}     # expected values of random scores: average-rank percentile of a hit = (n+1)/(2n); P(a hit is in the top ceil(10%)) = k/n
for m in METS: rows.append(dict(block="in vivo chance level", arm="random_scores", metric=m, rung_or_step="all", value=_chance[m], lo95=_chance[m], hi95=_chance[m], n=len(_ks), note=DEV + "analytic expectation for scores unrelated to the target, macro over the scored experiments (no sampling interval: lo95 = hi95 = value); differs from the main text's .50 and .10 because these experiments are small (k = ceil(10% of rows) hits, average-rank percentile (n+1)/(2n))"))
for a, pe in CTRL.items():
    ks = sorted(pe); labs_of = np.array([pe[e][0] for e in ks]); lev = boot(ks, lambda k, pe=pe: np.array([pe[e][2] for e in k]), labs_of)
    for j, m in enumerate(METS): rows.append(dict(block="in vivo scrambled-target control levels", arm=a + "_scr", metric=m, rung_or_step="EXP7", value=lev[0][j], lo95=lev[1][j], hi95=lev[2][j], n=len(ks), note=DEV + f"{ARM_NOTE[a]}; training targets permuted inside each training experiment, all 7 EXP7 folds, seed 7; a model that learned nothing transferable scores about chance (rho 0, hit percentile .5, capture .1; a small negative rho is possible because experiments in one fold share the same spurious pattern, so the effective sample is the 7 folds); " + SIGN_L))
exp_cells = {(f"in vivo {kind}{suf}", a, m, r) for suf, _, _ in VIEWS for kind in ("levels", "drop") for a in ARMS for m in METS for r in rungs_of(a) if not (kind == "drop" and r == REF)} | {("in vivo scrambled-target control levels", a + "_scr", m, "EXP7") for a in CTRL for m in METS} | {("in vivo paired rung difference", a, m, "BUT70_7 minus EXP7") for a in ARMS for m in METS} | {("in vivo chance level", "random_scores", m, "all") for m in METS}
seen = {}
for r in rows:
    k = (r["block"], r["arm"], r["metric"], r["rung_or_step"]); seen[k] = seen.get(k, 0) + 1
dup = [k for k, c in seen.items() if c > 1]; miss = sorted(exp_cells - set(seen)); extra = sorted(set(seen) - exp_cells)
if dup or miss or extra: sys.exit(f"cache cells wrong: duplicated {dup[:3]}, missing {miss[:3]}, unexpected {extra[:3]}")
with open(f"{FIG}/supp_vivo_data.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["block", "arm", "metric", "rung_or_step", "value", "lo95", "hi95", "n", "note"]); w.writeheader(); w.writerows(rows)
print("wrote results/supp_vivo_data.csv", len(rows), "rows; arms", ARMS, "; cells complete; experiments excluded everywhere for constant scores (identical inputs):", CONST_EXP, [nrows_ for nrows_ in [int((exp_ == e).sum()) for e in CONST_EXP]], "rows")
for r in rows:
    if r["block"] in ("in vivo levels", "in vivo drop") and r["metric"] == "rho": print(f"{r['block']:15s} {r['arm']:18s} {r['rung_or_step']:8s} rho {r['value']:+.3f} [{r['lo95']:+.3f},{r['hi95']:+.3f}] n {r['n']}")
