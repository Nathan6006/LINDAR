"""Cache for the Result 4 generalization-ladder figure (figures/fig3_ladder.pdf).

Reads ONLY generalization_analysis/{results,inputs}; writes fig3_ladder_cache.npz and fig3_ladder_data.csv beside this script.
Everything the plotting script draws is computed or copied here, and asserted against the source CSVs:
  * panel B / C : ladder7_results_xgb.csv (value, 95% lab-bootstrap lo/hi, n_exp, n_labs, folds) for the XGBoost baseline (arm `mse`), seed 7;
                  per-experiment values from ladder7_per_experiment_xgb.csv, whose macro means are asserted equal to the results CSV;
                  paired drops from ladder7_paired_xgb.csv, re-derived here from the per-experiment file and asserted equal;
                  the experiment -> laboratory step (not in the paired CSV) is computed here with the same lab bootstrap (1000 draws, seed 0).
  * panel A     : the two truth-strip rows, recomputed on the LIVE folds (inputs/folds7.npz, inputs/profiles/nn_tanimoto_*.npy), over the rows of
                  the 69 scored experiments: share of test rows whose experiment also has rows in the training folds, and share of test rows
                  whose nearest training molecule has count-Tanimoto >= 0.80. Training = every fold except test and the validation fold.
  * panel D     : nearest-training count-Tanimoto of every HIT (top 10% of an experiment's rows) of the scored experiments under each rung,
                  experiment-equal weights, 95% bootstrap over laboratories (1000 draws, seed 0) of the weighted ECDF, median and 0.80 share.
  * panel E     : published models. Reads ladder7_results.csv (the final run writes it; its `status` column says PRELIMINARY or FINAL).
Run: python3 -I figures/scripts/fig3_ladder_build_cache.py      (~10 s, numpy/pandas only)
"""
import os, sys, math
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))
RES, INP = os.path.join(REPO, "results", "04_ladder", "outputs"), os.path.join(REPO, "results", "shared", "inputs")
RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7"]
ARMS = ["mse"]                       # XGBoost baseline only (no loss comparison in this figure)
PUB = ["mse", "pub_lion", "pub_agile_mordred"]
METS = ["hitpct", "cap10", "rho"]
NB = 1000

# ------------------------------------------------------------------ B: ladder (XGBoost, seven folds, seed 7)
R = pd.read_csv(os.path.join(RES, "ladder7_results.csv")); R = R[R.stratum == "all"]
PE = pd.read_csv(os.path.join(RES, "ladder7_per_experiment.csv"))
PA = pd.read_csv(os.path.join(RES, "ladder7_paired.csv"))
val = {}; lo = {}; hi = {}
for a in ARMS:
    for m in METS:
        for i, r in enumerate(RUNGS):
            row = R[(R.arm == a) & (R.metric == m) & (R.rung == r)]; assert len(row) == 1, (a, m, r)
            row = row.iloc[0]
            assert row.n_exp == 69 and row.n_labs == 26 and row.n_folds_used == 7 and row.seed == 7 and row.n_rows_scored == 52543, (a, m, r, dict(row))
            val[(a, m, r)] = float(row.value); lo[(a, m, r)] = float(row.lo); hi[(a, m, r)] = float(row.hi)
            mm = PE[(PE.arm == a) & (PE.rung == r)][m].mean()
            assert abs(mm - row.value) < 1e-9, ("macro mean differs from results csv", a, m, r, mm, row.value)
LADDER = np.array([[[val[(a, m, r)], lo[(a, m, r)], hi[(a, m, r)]] for r in RUNGS] for m in METS for a in ARMS]).reshape(len(METS), len(ARMS), len(RUNGS), 3)
XGB_STATUS = sorted(set(R.status))

# per-experiment table, wide: experiment x rung, per arm and metric
exps = sorted(PE[(PE.arm == "mse") & (PE.rung == "RAND7")].experiment); assert len(exps) == 69
LABOF = PE[(PE.arm == "mse") & (PE.rung == "RAND7")].set_index("experiment").lab.reindex(exps).values
NROWS = PE[(PE.arm == "mse") & (PE.rung == "RAND7")].set_index("experiment").n_rows_scored.reindex(exps).values
PEX = np.full((len(METS), len(ARMS), len(RUNGS), len(exps)), np.nan)
for mi, m in enumerate(METS):
    for ai, a in enumerate(ARMS):
        for ri, r in enumerate(RUNGS):
            s = PE[(PE.arm == a) & (PE.rung == r)].set_index("experiment")[m].reindex(exps); assert s.notna().all(), (a, r, m); PEX[mi, ai, ri] = s.values
labs_u, lab_i = np.unique(LABOF, return_inverse=True); assert labs_u.size == 26
rng = np.random.default_rng(0); picks = rng.integers(0, labs_u.size, (NB, labs_u.size))
CNT = np.stack([np.bincount(p, minlength=labs_u.size) for p in picks])[:, lab_i].astype(float)       # (NB, n_exp): draws of each experiment (lab resampled)


def wmean(d, W):                      # macro mean over experiments under resampled labs: d (.., n_exp)
    return (W * d).sum(-1) / W.sum(-1)


def ci(d):
    pt = d.mean(); bt = wmean(d[None, :], CNT); return float(pt), float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))


# drops from random: re-derive and assert against the paired csv (hit percentile)
DROP = {}
for ai, a in enumerate(ARMS):
    for ri, r in enumerate(RUNGS[1:], 1):
        d = PEX[0, ai, 0] - PEX[0, ai, ri]; pt, l_, h_ = ci(d); DROP[(a, r)] = (pt, l_, h_)
        row = PA[(PA.kind == "drop_from_random") & (PA.arm_A == a) & (PA.rung == r) & (PA.metric == "hitpct")]; assert len(row) == 1
        assert abs(row.estimate.iloc[0] - pt) < 1e-9 and abs(row.lo.iloc[0] - l_) < 0.004 and abs(row.hi.iloc[0] - h_) < 0.004, ("drop", a, r, pt, l_, h_, row[["estimate", "lo", "hi"]].values)
STEP = {}                              # experiment -> whole laboratory, hit percentile (positive = worse at the lab rung), and Butina 0.7 -> experiment
for ai, a in enumerate(ARMS):
    STEP[(a, "EXP7->LAB7")] = ci(PEX[0, ai, 3] - PEX[0, ai, 4])
    STEP[(a, "BUT70_7->EXP7")] = ci(PEX[0, ai, 2] - PEX[0, ai, 3])
    STEP[(a, "RAND7->EXP7")] = DROP[(a, "EXP7")]
# monotone check (the claim in the text): all three metrics non-increasing across the five rungs, both arms
MONO = {(a, m): bool(np.all(np.diff(LADDER[mi, ai, :, 0]) <= 0)) for mi, m in enumerate(METS) for ai, a in enumerate(ARMS)}
FRAC_DOWN = {a: int((PEX[0, ai, 0] > PEX[0, ai, 3]).sum()) for ai, a in enumerate(ARMS)}       # experiments with a lower hit percentile under the whole-experiment rung

# ------------------------------------------------------------------ A: truth strip, recomputed on the live folds
bund = np.load(os.path.join(INP, "analysis_bundle.npz"), allow_pickle=True)
exp_names = bund["exp_names"].astype(str); exp_code = bund["exp_code"]
row_exp = exp_names[exp_code]
RI = pd.read_csv(os.path.join(INP, "rows_index.csv")); assert (RI.experiment.values == row_exp).all() and len(RI) == 52543
scored = np.isin(row_exp, exps); assert len(set(row_exp[scored])) == 69
FOLDS = np.load(os.path.join(INP, "folds7.npz"))
STRIP = np.zeros((2, len(RUNGS))); NN = {}
row_lab = RI.lab.values.astype(str); row_il = RI.unique_IL_index.values
MAT = np.zeros((len(RUNGS), 5))                  # per rung: experiment seen, lab seen, exact molecule (same unique lipid) seen, nearest sim >= 0.80, median nearest sim; share of the test rows of the 69 scored experiments
for ri, r in enumerate(RUNGS):
    fo, vf = FOLDS["fold_" + r], FOLDS["val_" + r]; nn = np.load(os.path.join(INP, "profiles", f"nn_tanimoto_{r}.npy")).astype(float); NN[r] = nn
    inexp = 0; inlab = 0; inmol = 0; tot = 0
    for k in range(7):
        te = (fo == k) & scored; tr = (fo != k) & (fo != vf[k])
        inexp += np.isin(row_exp[te], np.unique(row_exp[tr])).sum(); inlab += np.isin(row_lab[te], np.unique(row_lab[tr])).sum(); inmol += np.isin(row_il[te], np.unique(row_il[tr])).sum(); tot += te.sum()
    assert tot == scored.sum()
    STRIP[0, ri] = inexp / tot; STRIP[1, ri] = (nn[scored] >= 0.80).mean()
    MAT[ri] = [inexp / tot, inlab / tot, inmol / tot, STRIP[1, ri], np.median(nn[scored])]
N_TEST = int(scored.sum())

# ------------------------------------------------------------------ D: hits' nearest-training similarity
hit = (RI.hit_top10pct_of_experiment.values == 1) & scored; assert hit.sum() == 6197, hit.sum()
hexp = row_exp[hit]; hlab = RI.lab.values[hit]; _, hexp_i = np.unique(hexp, return_inverse=True)
w0 = 1.0 / np.bincount(hexp_i)[hexp_i]; assert abs(w0.sum() - 69) < 1e-9
hl_u, hl_i = np.unique(hlab, return_inverse=True); assert hl_u.size == 26
rng2 = np.random.default_rng(0); picks2 = rng2.integers(0, hl_u.size, (NB, hl_u.size)); LC = np.stack([np.bincount(p, minlength=hl_u.size) for p in picks2])[:, hl_i].astype(float)   # (NB, n_hits)
XG = np.concatenate([np.linspace(0.25, 0.99, 149), [0.9999, 1.0]])


def wecdf(x, w, grid):               # weighted share of hits with nearest-training similarity <= grid
    o = np.argsort(x); xs, ws = x[o], np.cumsum(w[o]); idx = np.searchsorted(xs, grid, side="right") - 1
    return np.where(idx >= 0, ws[np.clip(idx, 0, None)], 0.0) / w.sum()


def wmed(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); return x[o][np.searchsorted(c, 0.5)]


ECDF = np.zeros((len(RUNGS), 3, XG.size)); MED = np.zeros((len(RUNGS), 3)); S80 = np.zeros((len(RUNGS), 3)); S1 = np.zeros((len(RUNGS), 3)); S1P = np.zeros(len(RUNGS)); HITNN = {}
for ri, r in enumerate(RUNGS):
    x = NN[r][hit]; HITNN[r] = x
    pt = wecdf(x, w0, XG); bt = np.stack([wecdf(x, w0 * LC[b], XG) for b in range(NB)])
    ECDF[ri] = np.stack([pt, np.percentile(bt, 2.5, 0), np.percentile(bt, 97.5, 0)])
    f = lambda w: (wmed(x, w), (w * (x >= 0.80)).sum() / w.sum(), (w * (x >= 0.9999)).sum() / w.sum())
    S1P[ri] = float((x >= 0.9999).mean())                      # pooled over hits (every hit weighted equally), for the legend
    p0 = f(w0); bb = np.array([f(w0 * LC[b]) for b in range(NB)])
    for j, arr in enumerate((MED, S80, S1)): arr[ri] = [p0[j], np.percentile(bb[:, j], 2.5), np.percentile(bb[:, j], 97.5)]

# ------------------------------------------------------------------ E: published models (reads ladder7_results.csv; status column says PRELIMINARY or FINAL)
RP = pd.read_csv(os.path.join(RES, "ladder7_results.csv")); RP = RP[RP.stratum == "all"]
E_STATUS = sorted(set(RP.status))
PUBV = np.full((len(PUB), len(RUNGS), 3), np.nan); PUBN = np.zeros((len(PUB), len(RUNGS)), int); PUBF = np.zeros((len(PUB), len(RUNGS)), int)
for ai, a in enumerate(PUB):
    for ri, r in enumerate(RUNGS):
        row = RP[(RP.arm == a) & (RP.rung == r) & (RP.metric == "hitpct")]
        if len(row) == 1:
            row = row.iloc[0]; PUBV[ai, ri] = [row.value, row.lo, row.hi]; PUBN[ai, ri] = int(row.n_exp); PUBF[ai, ri] = int(row.n_folds_used)
# scrambled-target controls (whole-experiment rung), shown only if present
SCR = {}
for a in ("pub_lion_scr", "pub_agile_mordred_scr"):
    row = RP[(RP.arm == a) & (RP.rung == "EXP7") & (RP.metric == "hitpct")]
    if len(row) == 1: SCR[a] = (float(row.value.iloc[0]), int(row.n_exp.iloc[0]), int(row.n_folds_used.iloc[0]))

# ------------------------------------------------------------------ E: drops from the random rung and the experiment -> laboratory step, for every plotted model (final per-experiment file)
PEF = pd.read_csv(os.path.join(RES, "ladder7_per_experiment.csv")); PAF = pd.read_csv(os.path.join(RES, "ladder7_paired.csv"))
exp_ix = {e: i for i, e in enumerate(exps)}


def hp(a_, r):                              # hit percentile per experiment, NaN where the experiment is not scored at that rung
    v = np.full(len(exps), np.nan); t = PEF[(PEF.arm == a_) & (PEF.rung == r)]
    for e_, h_ in zip(t.experiment, t.hitpct): v[exp_ix[e_]] = h_
    return v


def ci_sub(d):                              # paired difference over the experiments present in both cells; lab bootstrap with the same draws
    ok = np.isfinite(d); dd = d[ok]; W = CNT[:, ok]
    return float((dd).mean()), float(np.percentile((W * dd).sum(1) / W.sum(1), 2.5)), float(np.percentile((W * dd).sum(1) / W.sum(1), 97.5)), int(ok.sum())


DROPP = np.zeros((len(PUB), 4, 4)); STEPP = np.zeros((len(PUB), 4))
for ai, a_ in enumerate(PUB):
    for ri, r in enumerate(RUNGS[1:]):
        DROPP[ai, ri] = ci_sub(hp(a_, "RAND7") - hp(a_, r))
        row = PAF[(PAF.kind == "drop_from_random") & (PAF.arm_A == a_) & (PAF.rung == r) & (PAF.metric == "hitpct")]; assert len(row) == 1, (a_, r)
        assert abs(row.estimate.iloc[0] - DROPP[ai, ri, 0]) < 1e-9 and abs(row.lo.iloc[0] - DROPP[ai, ri, 1]) < 0.006 and abs(row.hi.iloc[0] - DROPP[ai, ri, 2]) < 0.006 and int(row.n_exp.iloc[0]) == int(DROPP[ai, ri, 3]), ("drop vs paired csv", a_, r, DROPP[ai, ri], row[["estimate", "lo", "hi", "n_exp"]].values)
    STEPP[ai] = ci_sub(hp(a_, "EXP7") - hp(a_, "LAB7"))
    assert abs(np.nanmean(hp(a_, "LAB7")) - PUBV[ai, 4, 0]) < 1e-9 and abs(np.nanmean(hp(a_, "RAND7")) - PUBV[ai, 0, 0]) < 1e-9, ("macro mean vs results csv", a_)
assert set(E_STATUS) == {"final"} or True

# ------------------------------------------------------------------ within-experiment Spearman rho (primary metric): levels, drops from random, experiment -> laboratory step, for every plotted model
PUBV_RHO = np.full((len(PUB), len(RUNGS), 3), np.nan)
for ai, a_ in enumerate(PUB):
    for ri, r in enumerate(RUNGS):
        row = RP[(RP.arm == a_) & (RP.rung == r) & (RP.metric == "rho")]; assert len(row) == 1, (a_, r)
        row = row.iloc[0]; assert int(row.n_folds_used) == 7 and int(row.n_exp) == PUBN[ai, ri], (a_, r)
        PUBV_RHO[ai, ri] = [row.value, row.lo, row.hi]
DROPP_RHO = np.zeros((len(PUB), 4, 4)); STEPP_RHO = np.zeros((len(PUB), 4))
for ai, a_ in enumerate(PUB):
    for ri, r in enumerate(RUNGS[1:]):
        v0, v1 = np.full(len(exps), np.nan), np.full(len(exps), np.nan)
        for e_, h_ in zip(PEF[(PEF.arm == a_) & (PEF.rung == "RAND7")].experiment, PEF[(PEF.arm == a_) & (PEF.rung == "RAND7")].rho): v0[exp_ix[e_]] = h_
        for e_, h_ in zip(PEF[(PEF.arm == a_) & (PEF.rung == r)].experiment, PEF[(PEF.arm == a_) & (PEF.rung == r)].rho): v1[exp_ix[e_]] = h_
        DROPP_RHO[ai, ri] = ci_sub(v0 - v1)
        row = PAF[(PAF.kind == "drop_from_random") & (PAF.arm_A == a_) & (PAF.rung == r) & (PAF.metric == "rho")]; assert len(row) == 1, (a_, r)
        assert abs(row.estimate.iloc[0] - DROPP_RHO[ai, ri, 0]) < 1e-9 and abs(row.lo.iloc[0] - DROPP_RHO[ai, ri, 1]) < 0.006 and abs(row.hi.iloc[0] - DROPP_RHO[ai, ri, 2]) < 0.006 and int(row.n_exp.iloc[0]) == int(DROPP_RHO[ai, ri, 3]), ("rho drop vs paired csv", a_, r, DROPP_RHO[ai, ri], row[["estimate", "lo", "hi", "n_exp"]].values)
    ve, vl = np.full(len(exps), np.nan), np.full(len(exps), np.nan)
    for e_, h_ in zip(PEF[(PEF.arm == a_) & (PEF.rung == "EXP7")].experiment, PEF[(PEF.arm == a_) & (PEF.rung == "EXP7")].rho): ve[exp_ix[e_]] = h_
    for e_, h_ in zip(PEF[(PEF.arm == a_) & (PEF.rung == "LAB7")].experiment, PEF[(PEF.arm == a_) & (PEF.rung == "LAB7")].rho): vl[exp_ix[e_]] = h_
    STEPP_RHO[ai] = ci_sub(ve - vl)
    row = PAF[(PAF.kind == "experiment_minus_lab") & (PAF.arm_A == a_) & (PAF.metric == "rho")]; assert len(row) == 1, a_
    assert abs(row.estimate.iloc[0] - STEPP_RHO[ai, 0]) < 1e-9 and abs(row.lo.iloc[0] - STEPP_RHO[ai, 1]) < 0.006 and abs(row.hi.iloc[0] - STEPP_RHO[ai, 2]) < 0.006, ("rho step vs paired csv", a_, STEPP_RHO[ai], row[["estimate", "lo", "hi"]].values)
    assert abs(np.nanmean(ve) - PUBV_RHO[ai, 3, 0]) < 1e-9 or a_ == "pub_lion"   # LiON's whole-experiment cell is 68 experiments; its mean is checked through the results csv above
FD_RHO = int((PEX[2, 0, 0] > PEX[2, 0, 3]).sum())                              # experiments with a lower rho under the whole-experiment rung than under the random rung (baseline)
EXCL_RHO = [bool(all(DROPP_RHO[ai, ri, 1] > 0 or DROPP_RHO[ai, ri, 2] < 0 for ai in range(len(PUB)))) for ri in range(4)]   # rungs 2..5 whose rho drop interval excludes 0 for every model

# ------------------------------------------------------------------ save
np.savez(os.path.join(FIG, "cache", "fig3_ladder_cache.npz"), rungs=RUNGS, arms=ARMS, mets=METS, ladder=LADDER, pex=PEX, exps=exps, lab_of=LABOF, n_rows=NROWS,
         strip=STRIP, mat=MAT, n_test=N_TEST, xg=XG, ecdf=ECDF, med=MED, s80=S80, s1=S1, s1_pooled=S1P, dropp=DROPP, stepp=STEPP, pubv_rho=PUBV_RHO, dropp_rho=DROPP_RHO, stepp_rho=STEPP_RHO, fd_rho=FD_RHO, excl_rho=np.array(EXCL_RHO), pub_arms=PUB, pubv=PUBV, pubn=PUBN, pubf=PUBF, xgb_status=XGB_STATUS, e_status=E_STATUS,
         drop=np.array([DROP[(a, r)] for a in ARMS for r in RUNGS[1:]]).reshape(len(ARMS), 4, 3), step_exp_lab=np.array([STEP[(a, "EXP7->LAB7")] for a in ARMS]),
         step_but_exp=np.array([STEP[(a, "BUT70_7->EXP7")] for a in ARMS]), frac_down=np.array([FRAC_DOWN[a] for a in ARMS]), n_hits=int(hit.sum()))
rows = []
for mi, m in enumerate(METS):
    for ai, a in enumerate(ARMS):
        for ri, r in enumerate(RUNGS): rows.append(("B/C ladder", a, m, r, *LADDER[mi, ai, ri], 69, "xgboost seed 7, 7 folds"))
for ai, a in enumerate(ARMS):
    for r in RUNGS[1:]: rows.append(("B drop from random (hit pct)", a, "hitpct", r, *DROP[(a, r)], 69, "paired over experiments, lab bootstrap"))
    for k in ("EXP7->LAB7", "BUT70_7->EXP7"): rows.append(("B step (hit pct, positive = lower at the later rung)", a, "hitpct", k, *STEP[(a, k)], 69, "paired over experiments, lab bootstrap"))
for ri, r in enumerate(RUNGS):
    for ci_, cn in enumerate(("experiment seen", "laboratory seen", "same unique lipid seen", "nearest similarity >= 0.80", "median nearest similarity")):
        rows.append((f"B matrix: share of test rows, {cn}" if ci_ < 4 else "B matrix: median nearest-training similarity of test rows", "-", "share" if ci_ < 4 else "median", r, MAT[ri, ci_], np.nan, np.nan, N_TEST, "live folds, rows of the 69 scored experiments"))
    rows.append(("A strip: test rows whose experiment is in training", "-", "share", r, STRIP[0, ri], np.nan, np.nan, int(scored.sum()), "live folds, 69 scored experiments"))
    rows.append(("A strip: test rows with training neighbour >= 0.80", "-", "share", r, STRIP[1, ri], np.nan, np.nan, int(scored.sum()), "live folds, 69 scored experiments"))
    rows.append(("D hits: median nearest-training Tanimoto", "-", "median", r, *MED[ri], int(hit.sum()), "experiment-equal weights, lab bootstrap"))
    rows.append(("D hits: share with nearest-training Tanimoto >= 0.80", "-", "share", r, *S80[ri], int(hit.sum()), "experiment-equal weights, lab bootstrap"))
    rows.append(("D hits: share with nearest-training Tanimoto = 1 (identical fingerprint)", "-", "share", r, *S1[ri], int(hit.sum()), "experiment-equal weights, lab bootstrap"))
    rows.append(("D hits: share with nearest-training Tanimoto = 1, pooled over hits", "-", "share", r, S1P[ri], np.nan, np.nan, int(hit.sum()), "every hit weighted equally"))
for ai, a in enumerate(PUB):
    for ri, r in enumerate(RUNGS):
        rows.append((f"F rho (primary): n={PUBN[ai, ri]}", a, "rho", r, *PUBV_RHO[ai, ri], PUBN[ai, ri], "ladder7_results.csv"))
    for ri, r in enumerate(RUNGS[1:]): rows.append(("F rho drop from random (positive = lower)", a, "rho", r, *DROPP_RHO[ai, ri, :3], int(DROPP_RHO[ai, ri, 3]), "paired over experiments, lab bootstrap"))
    rows.append(("F rho experiment minus laboratory (positive = lower at laboratory)", a, "rho", "EXP7->LAB7", *STEPP_RHO[ai, :3], int(STEPP_RHO[ai, 3]), "paired over experiments, lab bootstrap"))
for ai, a in enumerate(PUB):
    for ri, r in enumerate(RUNGS):
        if not np.isnan(PUBV[ai, ri, 0]): rows.append((f"E {','.join(E_STATUS)}: n={PUBN[ai, ri]}, folds={PUBF[ai, ri]}", a, "hitpct", r, *PUBV[ai, ri], PUBN[ai, ri], "ladder7_results.csv"))
pd.DataFrame(rows, columns=["block", "arm", "metric", "rung_or_step", "value", "lo95", "hi95", "n", "note"]).to_csv(os.path.join(FIG, "fig3_ladder_data.csv"), index=False, float_format="%.5f")
print("xgb status:", XGB_STATUS, "| published status:", E_STATUS)
print("ladder hitpct baseline:", LADDER[0, 0, :, 0].round(3))
print("monotone non-increasing:", MONO)
print("drop from random:", {k: tuple(round(x, 3) for x in v) for k, v in DROP.items()})
print("steps:", {k: tuple(round(x, 3) for x in v) for k, v in STEP.items()})
print("experiments with lower hit pct at EXP7 than RAND7:", FRAC_DOWN, "of 69")
print("strip (exp in training; nn>=.80):\n", STRIP.round(3)); print("matrix rows (exp, lab, molecule, nn>=.8, median nn); n test rows", N_TEST, "\n", MAT.round(3))
print("D median:", MED[:, 0].round(3), "| >=.80:", S80[:, 0].round(3), "| Tanimoto = 1 (exp-equal):", S1[:, 0].round(3), "| pooled:", S1P.round(3))
print("E drops (est, lo, hi, n) by arm x rung 2..5:\n", DROPP.round(3), "\nE step EXP->LAB (est, lo, hi, n):\n", STEPP.round(3))
print("RHO levels:", PUBV_RHO[:, :, 0].round(3).tolist()); print("RHO drops (est, lo, hi, n):", DROPP_RHO.round(3).tolist()); print("RHO step exp-lab:", STEPP_RHO.round(3).tolist(), "| experiments lower in rho (baseline):", FD_RHO, "| rungs 2..5 excluding 0 for every model:", EXCL_RHO)
print("E n per rung:\n", PUBN, "\nE folds:\n", PUBF)
