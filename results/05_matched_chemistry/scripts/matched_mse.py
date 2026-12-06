"""Matched-chemistry (post-stratified) comparison, MSE arm only, XGBoost seed 7, five-rung ladder folds + head/tail chemistry splits.
Question: at the SAME nearest-training chemical distance, is the whole-experiment / whole-lab rung worse than a chemistry-only hold-out?

Design (hit percentile and capture, extended with rho, per-cell counts and a minimum-support rule):
  unit      hit level (hit percentile, capture@10%) and ROW level (within-experiment Spearman rho, which is not a hit quantity).
  cell      joint (head-group similarity bin x tail similarity bin) of the unit's nearest-training similarity in the split being scored; head bins edges .3 .5 .7 .9 .9999, tail bins .8 .9 .9999,
            tail-less lipids (NaN) their own bin: 30 cells. Profiles: inputs/profiles/r21_nn_head_*, r21_nn_tail_* (label-free, computed on each split's training folds).
  target    EXP7 or LAB7.  pool = chemistry splits.  The pool (all of its splits stacked) is re-weighted cell by cell to the target's cell mass; cells with no support on either side are dropped from BOTH sides.
  weights   each experiment has total weight 1 (hit: 1/#hits, row: 1/#rows) times the lab-bootstrap count of its lab (26 labs resampled with replacement, 1,000 draws, rng 0). The cell masses and the scaling are recomputed on every draw.
  hit-level value = weighted mean of the hit metric over the (supported) hits; row-level value = macro mean over experiments of the weighted Spearman, where weighted Spearman = weighted Pearson (weights = cell weights) of the
            within-experiment rank of the score and of y (ranks over ALL of the experiment's rows in that split, unweighted); experiments where either side has no weight or no variance are dropped from both sides.
  penalty   target minus matched chemistry (negative = the target rung is worse than chemistry at the same distance).
  support rule (sensitivity): keep a cell only if it holds >= 30 target hits and >= 30 pool hits (hit level), >= 300 target rows and >= 300 pool rows (row level), counted unweighted.
Pools: ALL = RAND7 MOL7 BUT50_7 BUT60_7 BUT70_7 HEAD30_7 HEAD50_7 TAIL60_7 ; WHOLE = RAND7 MOL7 BUT50_7 BUT60_7 BUT70_7.
Matching is GLOBAL (cell masses are pooled over all experiments, experiment-equal), not within each experiment: per-experiment cell distributions of target and matched pool still differ (median total-variation distance .65 against .79 unmatched).
Also writes matched_mse_by_split.csv (target against each single chemistry split) and the residual share of the fall from random with its paired lab-bootstrap interval.
Writes results/matched_mse_estimates.csv, matched_mse_cells.csv, matched_mse_selftest.txt.   python3 -I -B matched_mse.py   (env MATCHED_NB, default 1000)"""
import os, sys, csv, math
import numpy as np
from scipy.stats import rankdata, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
import lab
NB = int(os.environ.get("MATCHED_NB", 1000)); RES = OUT; SC = os.path.join(SHARED, "scores", "xgboost"); PR = os.path.join(SHARED, "inputs", "profiles")
CHEM = ["RAND7", "MOL7", "BUT50_7", "BUT60_7", "BUT70_7", "HEAD30_7", "HEAD50_7", "TAIL60_7"]; WHOLE = CHEM[:5]; TARGETS = ["EXP7", "LAB7"]; ALL = CHEM + TARGETS
POOLS = {"all chemistry (with head/tail splits)": CHEM, "whole-lipid chemistry (random, exact molecule, Butina 0.5/0.6/0.7)": WHOLE}
b = lab.load_bundle(); expc = b["exp_code"]; y = b["y"]; rel = b["rel_eval"]; labc = b["lab_code"]; N = y.size
S = {p: np.load(f"{SC}/{p}/mse__seed7.npy").astype(np.float64) for p in ALL}
SIM = {p: {k: np.load(f"{PR}/{f}_{p}.npy").astype(np.float64) for k, f in (("head", "r21_nn_head"), ("tail", "r21_nn_tail"))} for p in ALL}
# admissible experiments = the ladder's rule on the random rung (n >= 8, some hits, not all hits, non-constant scores)
adm = [int(e) for e in np.unique(expc) if (expc == e).sum() >= 8 and 0 < (rel[expc == e] == 3).sum() < (expc == e).sum() and np.ptp(S["RAND7"][expc == e]) > 0]
adm_set = set(adm); rows = np.where(np.isin(expc, adm))[0]; NR = rows.size
eid = np.searchsorted(np.array(adm), expc[rows]); NE = len(adm)                              # experiment index of every scored row
nE = np.bincount(eid, minlength=NE).astype(float)
labs = np.unique(labc[rows]); lidx_row = np.searchsorted(labs, labc[rows]); NL = labs.size
lab_of_exp = np.array([labc[rows][eid == e][0] for e in range(NE)]); lidx_exp = np.searchsorted(labs, lab_of_exp)
hit_loc = np.where(rel[rows] == 3)[0]; NH = hit_loc.size; hexp = eid[hit_loc]; nH = np.bincount(hexp, minlength=NE).astype(float)
def within_rank(v):                                                                              # average rank / n inside each experiment, for every scored row
    r = np.zeros(NR)
    for e in range(NE):
        m = np.where(eid == e)[0]; r[m] = rankdata(v[rows][m]) / m.size
    return r
RY = within_rank(y)
RS = {p: within_rank(S[p]) for p in ALL}
def cap_prob(v):                                                                                 # P(hit is in the top ceil(10%) of its experiment) under random tie-breaking
    out = np.zeros(NH)
    for e in range(NE):
        m = np.where(eid == e)[0]; s = v[rows][m]; n = s.size; k = math.ceil(0.10 * n); srt = np.sort(s)
        hs = np.where(hexp == e)[0]; sv = v[rows][hit_loc[hs]]
        right = np.searchsorted(srt, sv, "right"); left = np.searchsorted(srt, sv, "left")
        out[hs] = np.clip((k - (n - right)) / (right - left), 0.0, 1.0)
    return out
PCT = {p: RS[p][hit_loc] for p in ALL}; CAP = {p: cap_prob(S[p]) for p in ALL}
HBn = [0.3, 0.5, 0.7, 0.9, 0.9999]; TBn = [float(x) for x in os.environ.get("MATCHED_TAIL_EDGES", "0.8,0.9,0.9999").split(",")]; SUF = os.environ.get("MATCHED_SUFFIX", "")      # default tail edges .8 .9 .9999; MATCHED_TAIL_EDGES=0.5,0.65,0.8,0.9,0.9999 MATCHED_SUFFIX=_tail7 is the finer-tail sensitivity run
CELL_MODE = os.environ.get("MATCHED_CELL_MODE", "headtail")                                  # "whole" (sensitivity, MATCHED_SUFFIX=_whole): one axis, whole-lipid nearest-training count-Tanimoto (inputs/profiles/nn_tanimoto_*.npy)
if CELL_MODE == "whole":
    WSIM = {p: np.load(f"{PR}/nn_tanimoto_{p}.npy").astype(np.float64) for p in ALL}
    _pool_sims = np.concatenate([WSIM[p][rows] for p in ALL]); WE = np.unique(np.concatenate([np.quantile(_pool_sims, np.linspace(0, 1, 31)[1:-1]), [0.9999]]))     # 29 quantile edges of the pooled label-free similarity over all ten splits + the identical-molecule edge, duplicates merged
    NT = 1; NC = len(WE) + 1
else: NT = len(TBn) + 2; NC = (len(HBn) + 1) * NT                                                  # tail bins 0..len(TBn), tail-less lipids = len(TBn)+1
def cells(p):
    if CELL_MODE == "whole": return np.digitize(WSIM[p][rows], WE).astype(int)
    h = np.digitize(SIM[p]["head"][rows], HBn); t = np.digitize(SIM[p]["tail"][rows], TBn); t = np.where(np.isnan(SIM[p]["tail"][rows]), len(TBn) + 1, t)
    return (h * NT + t).astype(int)
CELL = {p: cells(p) for p in ALL}
if CELL_MODE == "whole": open(f"{RES}/matched_mse{SUF}_edges.txt", "w").write("whole-lipid nearest-training Tanimoto bin edges (%d cells): " % NC + ", ".join(f"{e:.4f}" for e in WE) + "\n")
rng = np.random.default_rng(0); CNT = np.stack([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(NB)]).astype(float)      # draws x labs
CNT1 = np.ones((1, NL))                                                                          # the point estimate = no resampling
# ------------------------------------------------------------------ hit level
def hit_match(metric, target, pool, c, min_n=0):
    """c = lab counts (NL,). returns (penalty, target value, pool value, coverage) at hit level; weights: experiment total 1 x lab count."""
    base = c[lidx_row[hit_loc]] / nH[hexp]
    ct = CELL[target][hit_loc]; cp = np.concatenate([CELL[p][hit_loc] for p in pool]); wp0 = np.tile(base, len(pool))
    vt = (PCT if metric == "hitpct" else CAP)[target]; vp = np.concatenate([(PCT if metric == "hitpct" else CAP)[p] for p in pool])
    mT = np.bincount(ct, base, NC); mP = np.bincount(cp, wp0, NC); sup = (mT > 0) & (mP > 0)
    if min_n:
        pres = c[lidx_row[hit_loc]] > 0
        nt = np.bincount(ct, weights=pres, minlength=NC); npl = np.bincount(cp, weights=np.tile(pres, len(pool)), minlength=NC)
        sup &= (nt >= min_n) & (npl >= min_n)
    sc = np.where(sup, mT / np.where(mP > 0, mP, 1), 0.0)
    wt = base * sup[ct]; wpp = wp0 * sc[cp]
    if wt.sum() <= 0: return (np.nan,) * 4
    tv = (wt * vt).sum() / wt.sum(); pv = (wpp * vp).sum() / wpp.sum()
    return tv - pv, tv, pv, wt.sum() / base.sum()
# ------------------------------------------------------------------ row level (rho)
def wcorr(x, yv, w, g, G_):                                                                      # weighted Pearson per group g (0..G_-1)
    W = np.bincount(g, w, G_); ok = W > 0; Wd = np.where(ok, W, 1.0)
    mx = np.bincount(g, w * x, G_) / Wd; my = np.bincount(g, w * yv, G_) / Wd
    cxy = np.bincount(g, w * x * yv, G_) / Wd - mx * my; vx = np.bincount(g, w * x * x, G_) / Wd - mx * mx; vy = np.bincount(g, w * yv * yv, G_) / Wd - my * my
    with np.errstate(invalid="ignore", divide="ignore"): r = cxy / np.sqrt(vx * vy)
    return np.where(ok & (vx > 1e-12) & (vy > 1e-12), r, np.nan)
def row_match(target, pool, c, min_n=0):
    base = c[lidx_row] / nE[eid]
    ct = CELL[target]; cp = np.concatenate([CELL[p] for p in pool]); wp0 = np.tile(base, len(pool))
    mT = np.bincount(ct, base, NC); mP = np.bincount(cp, wp0, NC); sup = (mT > 0) & (mP > 0)
    if min_n:
        pres = c[lidx_row] > 0
        sup &= (np.bincount(ct, weights=pres, minlength=NC) >= min_n) & (np.bincount(cp, weights=np.tile(pres, len(pool)), minlength=NC) >= min_n)
    sc = np.where(sup, mT / np.where(mP > 0, mP, 1), 0.0)
    wt = base * sup[ct]; wpp = wp0 * sc[cp]
    rt = wcorr(RS[target], RY, wt, eid, NE); rp = wcorr(np.concatenate([RS[p] for p in pool]), np.tile(RY, len(pool)), wpp, np.tile(eid, len(pool)), NE)
    ok = np.isfinite(rt) & np.isfinite(rp) & (c[lidx_exp] > 0)
    if not ok.any(): return (np.nan,) * 4
    wE = c[lidx_exp][ok]; tv = (wE * rt[ok]).sum() / wE.sum(); pv = (wE * rp[ok]).sum() / wE.sum()
    return tv - pv, tv, pv, wt.sum() / base.sum()
def ci(fn):
    pt = fn(CNT1[0]); bt = np.array([fn(c)[0] for c in CNT]); return pt, np.nanpercentile(bt, 2.5), np.nanpercentile(bt, 97.5), int(np.isfinite(bt).sum())
# ------------------------------------------------------------------ self-tests
T = []
def chk(name, ok, detail=""): T.append(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"); assert ok, name
# (1) unweighted weighted-Pearson on ranks == scipy Spearman per experiment, on every split
for p in ("RAND7", "EXP7", "LAB7"):
    r = wcorr(RS[p], RY, np.ones(NR), eid, NE); ref = np.array([spearmanr(S[p][rows][eid == e], y[rows][eid == e])[0] for e in range(NE)])
    chk(f"weighted corr (unit weights) = scipy spearman, {p}", np.nanmax(np.abs(r - ref)) < 1e-9, f"max abs diff {np.nanmax(np.abs(r - ref)):.2e}")
# (2) macro levels equal the final ladder (ladder7_results.csv, MSE seed 7: 'xgboost_only_full_folds_seed7' rows are for the same vectors)
L = {(r["arm"], r["rung"], r["metric"]): float(r["value"]) for r in csv.DictReader(open(f"{LADDER}/ladder7_results.csv"))} if os.path.exists(f"{LADDER}/ladder7_results.csv") else {}
rho_macro = lambda p: float(np.nanmean(wcorr(RS[p], RY, np.ones(NR), eid, NE)))
for p, rung in (("RAND7", "RAND7"), ("EXP7", "EXP7"), ("LAB7", "LAB7")):
    mt = {"hitpct": float(np.mean([PCT[p][hexp == e].mean() for e in range(NE)])), "cap10": float(np.mean([CAP[p][hexp == e].mean() for e in range(NE)])), "rho": rho_macro(p)}
    for m, v in mt.items():
        k = ("mse", rung, m)
        if k in L: chk(f"macro {m} {p} = ladder7_results", abs(v - L[k]) < 1e-9, f"{v:.6f} vs {L[k]:.6f}")
        else: T.append(f"INFO  macro {m} {p} = {v:.6f} (no ladder7_results row {k} to compare)")
# (3) identity: pool = [target] gives penalty exactly 0 (hit level and row level)
for tg in TARGETS:
    for m in ("hitpct", "cap10"): chk(f"identity pool=[{tg}], {m}", abs(hit_match(m, tg, [tg], CNT1[0])[0]) < 1e-12)
    chk(f"identity pool=[{tg}], rho", abs(row_match(tg, [tg], CNT1[0])[0]) < 1e-12)
# (4) with all cells forced into one, the matched pool value is the plain stacked mean of the pool (reduction check on the weighting)
saved = {p: CELL[p].copy() for p in ALL}
for p in ALL: CELL[p] = np.zeros(NR, int)
v = hit_match("hitpct", "EXP7", CHEM, CNT1[0]); basew = 1.0 / nH[hexp]
ref_p = (np.tile(basew, len(CHEM)) * np.concatenate([PCT[p] for p in CHEM])).sum() / np.tile(basew, len(CHEM)).sum(); ref_t = (basew * PCT["EXP7"]).sum() / basew.sum()
chk("single-cell reduction (hit percentile)", abs(v[1] - ref_t) < 1e-12 and abs(v[2] - ref_p) < 1e-12 and abs(v[3] - 1) < 1e-12, f"target {v[1]:.6f}/{ref_t:.6f} pool {v[2]:.6f}/{ref_p:.6f}")
for p in ALL: CELL[p] = saved[p]
# (5) coverage is a share
chk("coverage in [0,1]", all(0 <= hit_match("hitpct", t, CHEM, CNT1[0])[3] <= 1 for t in TARGETS))
open(f"{RES}/matched_mse{SUF}_selftest.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
# ------------------------------------------------------------------ estimates
OUT = []; METRICS = [("rho", "within-experiment Spearman rho (row level, macro over experiments)"), ("hitpct", "hit percentile (hit level)"), ("cap10", "capture@10% (hit level)")]
for tg in TARGETS:
    for pn, pool in POOLS.items():
        for m, mdef in METRICS:
            for rule, mn in (("all supported cells", 0), ("min-support cells only", 300 if m == "rho" else 30)):
                f = (lambda c, m=m, tg=tg, pool=pool, mn=mn: row_match(tg, pool, c, mn)) if m == "rho" else (lambda c, m=m, tg=tg, pool=pool, mn=mn: hit_match(m, tg, pool, c, mn))
                pt, lo, hi, nok = ci(f)
                OUT.append(dict(target=tg, pool=pn, metric=m, metric_definition=mdef, cell_rule=rule, target_level_on_supported=pt[1], matched_chemistry_level=pt[2], penalty_target_minus_chemistry=pt[0], lo=lo, hi=hi,
                                excludes_zero=int(lo > 0 or hi < 0), coverage_of_target_mass=pt[3], n_valid_draws=nok, n_draws=NB, weighting="experiment-equal x lab bootstrap", seed=7, arm="mse"))
with open(f"{RES}/matched_mse{SUF}_estimates.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(OUT[0])); w.writeheader(); w.writerows(OUT)
# ------------------------------------------------------------------ per-cell table (unresampled, experiment-equal weights)
CR = []
for tg in TARGETS:
    for pn, pool in POOLS.items():
        base_h = 1.0 / nH[hexp]; ct = CELL[tg][hit_loc]; cp = np.concatenate([CELL[p][hit_loc] for p in pool]); wp0 = np.tile(base_h, len(pool))
        mT = np.bincount(ct, base_h, NC); mP = np.bincount(cp, wp0, NC); sc = np.where((mT > 0) & (mP > 0), mT / np.where(mP > 0, mP, 1), 0.0)
        ndist = np.array([len({int(h) for p in pool for h in np.where(CELL[p][hit_loc] == c)[0]}) for c in range(NC)])
        nt = np.bincount(ct, minlength=NC); npl = np.bincount(cp, minlength=NC); nsp = [np.bincount(CELL[p][hit_loc], minlength=NC) for p in pool]
        rt = np.bincount(CELL[tg], minlength=NC); rp = np.bincount(np.concatenate([CELL[p] for p in pool]), minlength=NC)
        wpp = wp0 * sc[cp]; ess = np.array([(wpp[cp == c].sum() ** 2 / (wpp[cp == c] ** 2).sum()) if (wpp[cp == c] ** 2).sum() > 0 else 0.0 for c in range(NC)])
        tot = mT[sc > 0].sum()
        for c in range(NC):
            if nt[c] == 0 and npl[c] == 0: continue
            tvals = {m: (base_h * ((PCT if m == "hitpct" else CAP)[tg]) * (ct == c)).sum() / max(mT[c], 1e-300) for m in ("hitpct", "cap10")}
            pvals = {m: (wpp * np.concatenate([(PCT if m == "hitpct" else CAP)[p] for p in pool]) * (cp == c)).sum() / max(wpp[cp == c].sum(), 1e-300) for m in ("hitpct", "cap10")}
            sup = sc[c] > 0
            CR.append(dict(target=tg, pool=pn, head_bin=c // NT, tail_bin=c % NT, n_target_hits=int(nt[c]), n_pool_hits_total=int(npl[c]), n_pool_distinct_hits=int(ndist[c]), n_pool_splits_with_hits=int(sum(1 for q in nsp if q[c] > 0)),
                           n_target_rows=int(rt[c]), n_pool_rows_total=int(rp[c]), target_weight_share=float(mT[c] / base_h.sum()), supported=int(sup), pool_effective_n_after_scaling=float(ess[c]),
                           target_hitpct=float(tvals["hitpct"]) if nt[c] else "", pool_matched_hitpct=float(pvals["hitpct"]) if sup else "",
                           contribution_to_hitpct_penalty=float(mT[c] / tot * (tvals["hitpct"] - pvals["hitpct"])) if sup else 0.0,
                           target_cap10=float(tvals["cap10"]) if nt[c] else "", pool_matched_cap10=float(pvals["cap10"]) if sup else ""))
with open(f"{RES}/matched_mse{SUF}_cells.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(CR[0])); w.writeheader(); w.writerows(CR)
# ------------------------------------------------------------------ residual share of the fall from random (paired bootstrap) and per-split penalties
def macro_full(p, m, c):                                                                         # full-rung macro level of split p with lab counts c (matches the ladder's macro mean at c = 1)
    if m == "rho": v = wcorr(RS[p], RY, np.ones(NR), eid, NE)
    else: v = np.array([(PCT if m == "hitpct" else CAP)[p][hexp == e].mean() for e in range(NE)])
    w = c[lidx_exp] * np.isfinite(v); return float((w * np.nan_to_num(v)).sum() / w.sum())
SH = []
for tg in TARGETS:
    for pn, pool in POOLS.items():
        for m, _ in METRICS:
            fn = (lambda c, m=m, tg=tg, pool=pool: row_match(tg, pool, c)) if m == "rho" else (lambda c, m=m, tg=tg, pool=pool: hit_match(m, tg, pool, c))
            pen = np.array([fn(c)[0] for c in CNT]); fall = np.array([macro_full("RAND7", m, c) - macro_full(tg, m, c) for c in CNT]); sh = -pen / fall
            p1, f1 = fn(CNT1[0])[0], macro_full("RAND7", m, CNT1[0]) - macro_full(tg, m, CNT1[0])
            SH.append(dict(target=tg, pool=pn, metric=m, fall_from_random=f1, fall_lo=np.nanpercentile(fall, 2.5), fall_hi=np.nanpercentile(fall, 97.5), residual_penalty=-p1, residual_share_of_fall=-p1 / f1,
                           share_lo=np.nanpercentile(sh, 2.5), share_hi=np.nanpercentile(sh, 97.5), arm="mse", seed=7, n_draws=NB))
with open(f"{RES}/matched_mse{SUF}_residual_share.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(SH[0])); w.writeheader(); w.writerows(SH)
BS = []
for tg in TARGETS:
    for q in CHEM:
        for m, _ in METRICS:
            fn = (lambda c, m=m, tg=tg, q=q: row_match(tg, [q], c)) if m == "rho" else (lambda c, m=m, tg=tg, q=q: hit_match(m, tg, [q], c))
            pt, lo, hi, nok = ci(fn); BS.append(dict(target=tg, pool_split=q, metric=m, target_level_on_supported=pt[1], matched_level=pt[2], penalty_target_minus_chemistry=pt[0], lo=lo, hi=hi, coverage_of_target_mass=pt[3], arm="mse", seed=7, n_draws=NB))
with open(f"{RES}/matched_mse{SUF}_by_split.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(BS[0])); w.writeheader(); w.writerows(BS)
print("wrote matched_mse_estimates.csv", len(OUT), "rows; matched_mse_cells.csv", len(CR), "rows")
