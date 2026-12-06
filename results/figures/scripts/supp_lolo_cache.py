"""Cache for the supplementary leave-one-laboratory-out figure: XGBoost pooled MSE ONLY (no lam, no deep models), 3 model seeds (7, 13, 42), the earlier 5-fold / leave-one-out protocols on the live corpus.
Per experiment and seed: within-experiment Spearman rho, hit percentile, capture@10% (expected value under random tie-breaking, not row order), hit = top 10% of an experiment's rows (rel_eval == 3); per experiment the mean over the three seeds;
macro mean over the scored experiments (each experiment weight 1; the ladder's rule: n >= 8, some but not all rows hits, non-constant scores); 95% bootstrap over laboratories (1,000 draws, rng 0, the same resample for every paired difference).
Blocks (cache layout of figures/scripts/fig3_ladder_data.csv: block,arm,metric,rung_or_step,value,lo95,hi95,n,note):
  LOLO levels      value = level (higher is better) for each protocol.
  LOLO drop        value = level(RAND5) minus level(protocol), paired over the same experiments; POSITIVE = worse than random (Result 4 sign convention).
  LOLO levels, experiments >= 20 rows   the same levels restricted to experiments with at least 20 rows (sensitivity).
  LOLO drop, experiments >= 20 rows     the same drops restricted likewise.
n = number of scored experiments in the cell (69 unless stated in the note). Exits non-zero on a missing or duplicated cell.
Reads scores/xgboost_lolo/<split>/mse__seed{7,13,42}.npy (provenance_code/stage_lolo_scores.sh) and inputs via code/lab.py. Writes results/supp_lolo_data.csv.   python3 -I -B supp_lolo_cache.py"""
import os, sys, csv, math
import numpy as np
from scipy.stats import rankdata, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); RROOT = os.path.dirname(os.path.dirname(HERE))   # results/
G = os.path.join(RROOT, "shared"); FIG = os.path.join(RROOT, "figures", "outputs"); sys.path.insert(0, os.path.join(G, "code"))
import lab
SPLITS = ["RAND5", "MOL5", "BUT60", "BUT70", "EHO4", "EXP5", "LOPO", "PUB5", "LAB5", "LOLO"]; SEEDS = (7, 13, 42); METS = ["rho", "hitpct", "cap10"]; NB = 1000
b = lab.load_bundle(); exp_ = b["exp_code"]; y_ = b["y"]; rel_ = b["rel_eval"]; labc = b["lab_code"]; N = y_.size
V = {s: [np.load(f"{G}/scores/xgboost_lolo/{s}/mse__seed{sd}.npy").astype(np.float64) for sd in SEEDS] for s in SPLITS}
for s in SPLITS:
    for v in V[s]:
        if v.shape != (N,) or not np.isfinite(v).all(): sys.exit(f"{s}: score vector has the wrong shape or non-finite entries")
def per_exp(v):
    out = {}
    for e in np.unique(exp_):
        ix = np.where(exp_ == e)[0]; n = ix.size; sc = v[ix]; h = rel_[ix] == 3
        if n < 8 or h.sum() == 0 or h.sum() == n or np.ptp(sc) == 0: continue
        k = max(1, math.ceil(0.10 * n)); c = np.sort(sc)[::-1][k - 1]; above = sc > c; tie = sc == c
        cap = (h[above].sum() + (k - above.sum()) / tie.sum() * h[tie].sum()) / h.sum()
        out[int(e)] = (int(labc[ix[0]]), n, np.array([spearmanr(sc, y_[ix])[0], (rankdata(sc) / n)[h].mean(), cap]))
    return out
PE = {}                                                                                          # PE[split][e] = (lab, n_rows, metrics averaged over the seeds present for that experiment)
for s in SPLITS:
    per = [per_exp(v) for v in V[s]]; keys = set.intersection(*[set(p) for p in per]); PE[s] = {e: (per[0][e][0], per[0][e][1], np.mean([p[e][2] for p in per], axis=0)) for e in keys}
def boot(ks, fn, nb=NB):
    L_ = np.array([PE["RAND5"][e][0] for e in ks]); ul = np.unique(L_); pos = np.searchsorted(ul, L_); rng = np.random.default_rng(0)
    cnt = np.stack([np.bincount(rng.integers(0, ul.size, ul.size), minlength=ul.size) for _ in range(nb)])[:, pos].astype(float)
    d = fn(ks); est = (cnt @ d) / cnt.sum(1)[:, None]; return d.mean(0), np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0)
rows = []; SIGN_L = "level, higher is better; chance rho 0, hit percentile .50, capture .10"; SIGN_D = "drop = RAND5 level minus protocol level, paired over the same experiments; POSITIVE = worse than random (Result 4 convention)"
for blk, minrows in (("LOLO", 0), ("LOLO, experiments >= 20 rows", 20)):
    for s in SPLITS:
        ks = sorted(e for e in PE[s] if e in PE["RAND5"] and PE["RAND5"][e][1] >= minrows and PE[s][e][1] >= minrows)
        lev = boot(ks, lambda k, s=s: np.array([PE[s][e][2] for e in k])); drp = boot(ks, lambda k, s=s: np.array([PE["RAND5"][e][2] - PE[s][e][2] for e in k]))
        nrand = len([e for e in PE["RAND5"] if PE["RAND5"][e][1] >= minrows]); note = f"xgboost pooled MSE, seeds 7/13/42 averaged per experiment, {len(SEEDS)} model seeds; " + ("" if len(ks) == nrand else f"{len(ks)} experiments scored (RAND5 scores {nrand}); ")
        for j, m in enumerate(METS):
            rows.append(dict(block=f"{blk} levels", arm="mse", metric=m, rung_or_step=s, value=lev[0][j], lo95=lev[1][j], hi95=lev[2][j], n=len(ks), note=note + SIGN_L))
            if s != "RAND5": rows.append(dict(block=f"{blk} drop", arm="mse", metric=m, rung_or_step=s, value=drp[0][j], lo95=drp[1][j], hi95=drp[2][j], n=len(ks), note=note + SIGN_D))
# ---- completeness: every expected cell exactly once
exp_cells = {(f"{blk} {kind}", "mse", m, s) for blk in ("LOLO", "LOLO, experiments >= 20 rows") for kind in ("levels", "drop") for m in METS for s in SPLITS if not (kind == "drop" and s == "RAND5")}
seen = {}
for r in rows:
    k = (r["block"], r["arm"], r["metric"], r["rung_or_step"]); seen[k] = seen.get(k, 0) + 1
dup = [k for k, c in seen.items() if c > 1]; miss = sorted(exp_cells - set(seen)); extra = sorted(set(seen) - exp_cells)
if dup or miss or extra: sys.exit(f"cache cells wrong: duplicated {dup[:3]}, missing {miss[:3]}, unexpected {extra[:3]}")
if any(r["arm"] != "mse" or "lam" in r["arm"] for r in rows): sys.exit("a non-MSE arm entered the cache")
with open(f"{FIG}/supp_lolo_data.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["block", "arm", "metric", "rung_or_step", "value", "lo95", "hi95", "n", "note"]); w.writeheader(); w.writerows(rows)
print("wrote results/supp_lolo_data.csv", len(rows), "rows; cells complete")
for r in rows:
    if r["block"] in ("LOLO levels", "LOLO drop") and r["rung_or_step"] in ("RAND5", "LAB5", "LOLO", "EXP5") and r["metric"] == "rho": print(f"{r['block']:12s} {r['rung_or_step']:6s} rho {r['value']:+.3f} [{r['lo95']:+.3f},{r['hi95']:+.3f}] n {r['n']}")
