"""Analysis-robustness sensitivities on the seven-fold ladder.

Three questions one can ask of the ladder without retraining anything, answered by
re-scoring the SAME frozen prediction vectors under different evaluation rules:

  6a  one row per ionizable lipid per experiment (evaluation side). An experiment that measures
      one lipid in many formulations contributes many rows to its own within-experiment metric.
      Collapse every (experiment, unique lipid) cell to its median score and median target, then
      recompute. The hit label is recomputed on the collapsed values (top 10% of the collapsed
      rows), because the row-level label does not survive the collapse.
  6b  per-experiment training weights. The `mse_ew=1` arm is the pooled-MSE model refit with every
      experiment carrying equal total weight; `mse` is the unweighted pooled fit. Both are already
      scored on every rung, so the sensitivity is a comparison, not a new run.
  7   minimum experiment size. The ladder admits an experiment at >= 8 scored rows. Recompute the
      macro means and the lab bootstrap at >= 8 (the ladder's own rule), >= 20, >= 30 and >= 50,
      and print the denominator at every cutoff so no number is quoted without its n.
  9   head-group and tail holdout rungs. HEAD30_7 / HEAD50_7 hold out whole head-group clusters and
      TAIL60_7 holds out tail clusters; BUT50_7 and BUT60_7 are the other Butina cutoffs. They are
      scored for the XGBoost arms only, so they are reported as a baseline-only sensitivity beside
      the five-rung ladder, never mixed into it.

Metric definitions, the admissibility rule, the common-rows mask and the lab bootstrap are taken
from ladder7.py unchanged, and the `base` variant is asserted against results/ladder7_results.csv
so a drift in either file fails this script rather than passing silently.

Reads  ../scores/xgboost/<rung>/<arm>__seed7.npy, ../scores/published/<rung>/<arm>__seed7/fold*.npy
Writes ../results/gate2_sensitivity.csv, gate2_sensitivity_perexp.csv, GATE2_SENSITIVITY.md

  python3 -I -B gate2_sensitivity.py
"""
import os, sys, re, csv, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
import lab
from scipy.stats import rankdata, spearmanr

SEED = 7
NB = int(os.environ.get("GATE2_NB", 1000))
RES = OUT
SC = os.path.join(SHARED, "scores")

LADDER = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7"]           # the paper's five rungs
EXTRA = ["BUT50_7", "BUT60_7", "HEAD30_7", "HEAD50_7", "TAIL60_7"]   # chemistry sensitivity rungs, XGBoost only
XL = {"RAND7": "random", "MOL7": "exact molecule", "BUT50_7": "Butina 0.5", "BUT60_7": "Butina 0.6",
      "BUT70_7": "Butina 0.7", "HEAD30_7": "head-group cluster 0.3", "HEAD50_7": "head-group cluster 0.5",
      "TAIL60_7": "tail cluster 0.6", "EXP7": "whole experiment", "LAB7": "whole laboratory"}
PRIMARY = ["mse", "pub_lion", "pub_agile_mordred"]              # the paper's three arms (lam is out of the paper)
WEIGHT_ARMS = ["mse", "mse_ew=1"]                               # 6b
AL = {"mse": "pooled MSE (XGBoost)", "mse_ew=1": "MSE, experiment-equal training weights (XGBoost)",
      "pub_lion": "LiON recipe (chemprop)", "pub_agile_mordred": "AGILE (graph encoder + Mordred)"}
METS = ["cap10", "hitpct", "rho"]
CHANCE = {"cap10": 0.10, "hitpct": 0.5, "rho": 0.0}
MIN_N = [8, 20, 30, 50]

b = lab.load_bundle()
N = b["y"].size
exp_ = b["exp_code"]; y_ = b["y"]; rel_ = b["rel_eval"]; labc = b["lab_code"]; U = b["uidx"]
SIGNOW = lab.folds7_signature()
FOLDS = {r: lab.get_folds(b, r) for r in LADDER + EXTRA if r in lab.PROTOCOLS7}


def slug(arm):
    return re.sub(r"[^A-Za-z0-9=,._+-]", "_", arm).replace(":", "@")


def load_vec(arm, rung):
    """-> (vector with NaN where not scored, sorted list of finished folds) or None. ladder7.py's loader."""
    if rung not in FOLDS:
        return None
    v = np.full(N, np.nan)
    if not arm.startswith("pub_"):
        f = f"{SC}/xgboost/{rung}/{arm}__seed{SEED}.npy"
        if not os.path.exists(f):
            return None
        v = np.load(f)
    else:
        d = f"{SC}/published/{rung}/{slug(arm)}__seed{SEED}"
        any_ = False
        for k, (tr, te) in enumerate(FOLDS[rung]):
            f = f"{d}/fold{k}.npy"
            if os.path.exists(f) and os.path.exists(f[:-4] + ".sig") and open(f[:-4] + ".sig").read().strip() == SIGNOW:
                s = np.load(f)
                assert s.shape == te.shape, (arm, rung, k)
                v[te] = s
                any_ = True
        if not any_:
            return None
    done = [k for k, (tr, te) in enumerate(FOLDS[rung]) if np.isfinite(v[te]).all()]
    return (v, done) if done else None


def metrics_from(sc, yy, hh):
    """cap10, hitpct, rho on one experiment's scores sc, targets yy, hit mask hh. ladder7.py's definitions."""
    n = sc.size
    k = max(1, math.ceil(0.10 * n))
    c = np.sort(sc)[::-1][k - 1]
    above = sc > c
    tie = sc == c
    cap = (hh[above].sum() + (k - above.sum()) / tie.sum() * hh[tie].sum()) / hh.sum()
    hitpct = (rankdata(sc) / n)[hh].mean()
    rho = 0.0 if np.ptp(sc) == 0 else spearmanr(sc, yy)[0]
    return cap, hitpct, rho


def per_exp_rows(v, mask, min_n):
    """Row level (the ladder's own unit). -> {exp: (lab, n, cap, hitpct, rho)}"""
    out = {}
    for e in np.unique(exp_[mask]):
        ix = np.where((exp_ == e) & mask & np.isfinite(v))[0]
        n = ix.size
        sc = v[ix]
        h = rel_[ix] == 3
        if n < min_n or h.sum() == 0 or h.sum() == n or np.ptp(sc) == 0:
            continue
        out[int(e)] = (int(labc[ix[0]]), n) + metrics_from(sc, y_[ix], h)
    return out


def per_exp_lipids(v, mask, min_n):
    """One row per ionizable lipid per experiment: collapse each (experiment, lipid) cell to its
    median score and median target, then relabel hits as the top 10% of the collapsed values."""
    out = {}
    for e in np.unique(exp_[mask]):
        ix = np.where((exp_ == e) & mask & np.isfinite(v))[0]
        if ix.size == 0:
            continue
        u = U[ix]
        order = np.argsort(u, kind="stable")
        ix = ix[order]; u = u[order]
        bounds = np.flatnonzero(np.r_[True, u[1:] != u[:-1], True])
        sc = np.array([np.median(v[ix[a:c]]) for a, c in zip(bounds[:-1], bounds[1:])])
        yy = np.array([np.median(y_[ix[a:c]]) for a, c in zip(bounds[:-1], bounds[1:])])
        n = sc.size
        if n < min_n or np.ptp(sc) == 0 or np.ptp(yy) == 0:
            continue
        k = max(1, math.ceil(0.10 * n))                       # the ladder's hit rule, applied to the collapsed rows
        cut = np.sort(yy)[::-1][k - 1]
        h = yy >= cut
        if h.sum() == 0 or h.sum() == n:
            continue
        out[int(e)] = (int(labc[ix[0]]), n) + metrics_from(sc, yy, h)
    return out


def boot_w(labidx, nb=NB, seed=0):
    ul = np.unique(labidx); L = ul.size
    pos = np.searchsorted(ul, labidx)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, L, (nb, L))
    cnt = np.stack([np.bincount(p, minlength=L) for p in picks])
    return cnt[:, pos].astype(float)


def stat(vals, labs_):
    vals = np.asarray(vals, float)
    if vals.shape[0] == 0:
        return None
    w = boot_w(np.asarray(labs_))
    est = (w @ vals) / w.sum(1, keepdims=True)
    return vals.mean(0), np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0), np.unique(labs_).size


def paired_drop(pe_rand, pe_rung, met_j):
    """random minus rung on the experiments BOTH admit, with the lab bootstrap resampling labs once
    per draw and applying the same resample to both arms (positive = the rung is worse than random)."""
    ks = sorted(set(pe_rand) & set(pe_rung))
    if not ks:
        return None
    d = np.array([pe_rand[e][2 + met_j] - pe_rung[e][2 + met_j] for e in ks])
    labs_ = [pe_rand[e][0] for e in ks]
    w = boot_w(np.asarray(labs_))
    est = (w @ d) / w.sum(1, keepdims=True)
    return float(d.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), len(ks)


# ---- load every vector and build the ladder's common-rows mask per rung -------------------------
VEC = {}; DONE = {}; MASK = {}
ALL_ARMS = sorted(set(PRIMARY + WEIGHT_ARMS))
for r in FOLDS:
    for a in ALL_ARMS:
        t = load_vec(a, r)
        if t:
            VEC[(a, r)] = t[0]; DONE[(a, r)] = t[1]
    prim = [a for a in PRIMARY if (a, r) in VEC]
    if not prim:
        prim = [a for a in ALL_ARMS if (a, r) in VEC]           # the extra rungs carry XGBoost arms only
    if not prim:
        continue
    common = sorted(set.intersection(*[set(DONE[(a, r)]) for a in prim]))
    m = np.zeros(N, bool)
    for k in common:
        m[FOLDS[r][k][1]] = True
    MASK[r] = (m, common, prim)

# ---- the grid ----------------------------------------------------------------------------------
U_ROW = "row (the ladder's unit)"
U_LIP = "one row per lipid per experiment"
UNITS = {U_ROW: per_exp_rows, U_LIP: per_exp_lipids}
rows_out = []; perexp_out = []
PE = {}
for r in sorted(MASK):
    m, common, prim = MASK[r]
    arms_here = [a for a in ALL_ARMS if (a, r) in VEC]
    for a in arms_here:
        mm = np.zeros(N, bool)
        for k in DONE[(a, r)]:
            mm[FOLDS[r][k][1]] = True
        use = m & mm
        for uname, fn in UNITS.items():
            for mn in MIN_N:
                pe = fn(VEC[(a, r)], use, mn)
                PE[(a, r, uname, mn)] = pe
                if not pe:
                    continue
                V = np.array([pe[e][2:] for e in pe])
                s = stat(V, [pe[e][0] for e in pe])
                for j, mt in enumerate(METS):
                    rows_out.append(dict(rung=r, rung_label=XL.get(r, r), arm=a, arm_label=AL.get(a, a),
                                         unit=uname, min_experiment_size=mn, metric=mt,
                                         value=s[0][j], lo=s[1][j], hi=s[2][j], chance=CHANCE[mt],
                                         n_experiments=len(pe), n_labs=s[3],
                                         n_units_scored=int(sum(pe[e][1] for e in pe)),
                                         n_folds_used=len(DONE[(a, r)]), seed=SEED))
                if mn == 8:
                    for e in pe:
                        perexp_out.append(dict(rung=r, arm=a, unit=uname,
                                               experiment=b["exp_names"][e], lab=b["lab_names"][pe[e][0]],
                                               n_units=pe[e][1], cap10=pe[e][2], hitpct=pe[e][3], rho=pe[e][4]))

# ---- paired drops from random --------------------------------------------------------------------
drops = []
for r in sorted(MASK):
    if r == "RAND7":
        continue
    for a in ALL_ARMS:
        for uname in UNITS:
            for mn in MIN_N:
                pr = PE.get((a, "RAND7", uname, mn)); pg = PE.get((a, r, uname, mn))
                if not pr or not pg:
                    continue
                for j, mt in enumerate(METS):
                    d = paired_drop(pr, pg, j)
                    if d is None:
                        continue
                    drops.append(dict(rung=r, rung_label=XL.get(r, r), arm=a, unit=uname,
                                      min_experiment_size=mn, metric=mt,
                                      drop_random_minus_rung=d[0], lo=d[1], hi=d[2],
                                      excludes_zero=int(d[1] > 0 or d[2] < 0), n_experiments=d[3]))


def wcsv(name, rows):
    p = os.path.join(RES, name)
    if not rows:
        open(p, "w").write("")
        return
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


wcsv("gate2_sensitivity.csv", rows_out)
wcsv("gate2_sensitivity_drops.csv", drops)
wcsv("gate2_sensitivity_perexp.csv", perexp_out)

# ---- self-check: the base variant must reproduce ladder7_results.csv -----------------------------
check = ["self-check: unit = row, min experiment size 8, stratum all -> results/ladder7_results.csv"]
ref = {}
lp = os.path.join(ROOT_DIR, "04_ladder", "outputs", "ladder7_results.csv")
if os.path.exists(lp):
    for x in csv.DictReader(open(lp)):
        if x["stratum"] == "all":
            ref[(x["rung"], x["arm"], x["metric"])] = (float(x["value"]), int(x["n_exp"]))
worst = 0.0; nchk = 0; bad = []
for x in rows_out:
    if x["unit"] != U_ROW or x["min_experiment_size"] != 8:
        continue
    k = (x["rung"], x["arm"], x["metric"])
    if k not in ref:
        continue
    nchk += 1
    d = abs(x["value"] - ref[k][0])
    worst = max(worst, d)
    if d > 1e-9 or x["n_experiments"] != ref[k][1]:
        bad.append(f"{k}: here {x['value']:.6f} n={x['n_experiments']}, ladder7 {ref[k][0]:.6f} n={ref[k][1]}")
check.append(f"  {nchk} cells compared, largest absolute difference {worst:.2e}")
check += ["  MISMATCH " + s for s in bad] or ["  every compared cell matches ladder7.py to 1e-9, with the same n_exp"]
assert not bad, "gate2_sensitivity disagrees with ladder7_results.csv:\n" + "\n".join(bad)

# ---- report ---------------------------------------------------------------------------------------
L = ["# Analysis robustness: unit of evaluation, training weights, experiment-size cutoff, chemistry rungs",
     "",
     f"Generated by `results/07_sensitivity/scripts/gate2_sensitivity.py` from the frozen seed-{SEED} score vectors. "
     "Nothing is retrained. Every number below is recomputed from the same predictions the ladder reports, under a "
     "different evaluation rule, so a difference is a property of the rule and not of a new fit.",
     "", "## Self-check", ""]
L += check
L += ["", "## 6a. One row per ionizable lipid per experiment (evaluation side)", "",
      "Each (experiment, lipid) cell is collapsed to its median score and median target, and hits are relabeled as "
      "the top 10% of the collapsed rows. Macro mean over experiments, 95% bootstrap over laboratories "
      f"({NB} draws), experiments with at least 8 units.", ""]


def table(unit_sel, arms, rungs, mn=8):
    out = ["| rung | arm | unit | n exp | n labs | units scored | rho [95%] | hit percentile [95%] | capture@10% [95%] |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rungs:
        for a in arms:
            cells = {x["metric"]: x for x in rows_out
                     if x["rung"] == r and x["arm"] == a and x["unit"] == unit_sel and x["min_experiment_size"] == mn}
            if len(cells) < 3:
                continue
            g = lambda mt: f"{cells[mt]['value']:.3f} [{cells[mt]['lo']:.3f}, {cells[mt]['hi']:.3f}]"
            c0 = cells["rho"]
            out.append(f"| {XL.get(r, r)} | {AL.get(a, a)} | {unit_sel} | {c0['n_experiments']} | {c0['n_labs']} | "
                       f"{c0['n_units_scored']:,} | {g('rho')} | {g('hitpct')} | {g('cap10')} |")
    return out


for u in UNITS:
    L += [f"### {u}", ""] + table(u, PRIMARY, LADDER) + [""]

L += ["### Paired drop from the random rung, both units", "",
      "Random minus rung, paired over the experiments both rungs admit, positive = the rung is worse than random. "
      "The lab bootstrap resamples laboratories once per draw and applies the same resample to both arms.", "",
      "| rung | arm | metric | row unit | one row per lipid |", "|---|---|---|---|---|"]
for r in [x for x in LADDER if x != "RAND7"]:
    for a in PRIMARY:
        for mt in METS:
            f = {x["unit"]: x for x in drops
                 if x["rung"] == r and x["arm"] == a and x["metric"] == mt and x["min_experiment_size"] == 8}
            if len(f) < 2:
                continue
            g = lambda u: (f"{f[u]['drop_random_minus_rung']:+.3f} [{f[u]['lo']:+.3f}, {f[u]['hi']:+.3f}]"
                           if u in f else "n/a")
            L.append(f"| {XL.get(r, r)} | {AL.get(a, a)} | {mt} | {g(U_ROW)} | {g(U_LIP)} |")

L += ["", "## 6b. Per-experiment training weights", "",
      "`mse_ew=1` is the same pooled-MSE XGBoost model refit with every experiment carrying equal total training "
      "weight. Equal-weight scoring across experiments does not by itself equalize training influence, so the two "
      "arms are compared on every rung at the ladder's own unit.", ""] + table(U_ROW, WEIGHT_ARMS, LADDER) + [""]

L += ["## 7. Minimum experiment size, with every denominator stated", "",
      "The ladder admits an experiment at 8 or more scored rows. Raising the cutoff drops small experiments from the "
      "macro mean; the number of experiments and of laboratories that survive each cutoff is printed beside the value "
      "so no number appears without its denominator.", "",
      "| rung | arm | min size | n exp | n labs | rows scored | rho [95%] | hit percentile [95%] | capture@10% [95%] |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in LADDER:
    for a in PRIMARY:
        for mn in MIN_N:
            cells = {x["metric"]: x for x in rows_out
                     if x["rung"] == r and x["arm"] == a and x["unit"] == U_ROW
                     and x["min_experiment_size"] == mn}
            if len(cells) < 3:
                continue
            g = lambda mt: f"{cells[mt]['value']:.3f} [{cells[mt]['lo']:.3f}, {cells[mt]['hi']:.3f}]"
            c0 = cells["rho"]
            L.append(f"| {XL.get(r, r)} | {AL.get(a, a)} | >= {mn} | {c0['n_experiments']} | {c0['n_labs']} | "
                     f"{c0['n_units_scored']:,} | {g('rho')} | {g('hitpct')} | {g('cap10')} |")

L += ["", "## 9. Head-group and tail holdout rungs (XGBoost baseline only)", "",
      "HEAD30_7 and HEAD50_7 hold out whole head-group clusters, TAIL60_7 holds out tail clusters, and BUT50_7 and "
      "BUT60_7 are the other two Butina cutoffs. Only the XGBoost arms were run on these rungs, so they are a "
      "baseline-only chemistry sensitivity and are never mixed into the five-rung ladder.", ""]
L += table(U_ROW, ["mse"], LADDER + EXTRA) + [""]
L += ["### Paired drop from random on the chemistry rungs, XGBoost baseline", "",
      "| rung | metric | drop (random minus rung) | 95% | excludes 0 | n exp |", "|---|---|---|---|---|---|"]
for r in [x for x in LADDER + EXTRA if x != "RAND7"]:
    for mt in METS:
        d = [x for x in drops if x["rung"] == r and x["arm"] == "mse" and x["metric"] == mt
             and x["unit"] == U_ROW and x["min_experiment_size"] == 8]
        if not d:
            continue
        d = d[0]
        L.append(f"| {XL.get(r, r)} | {mt} | {d['drop_random_minus_rung']:+.3f} | "
                 f"[{d['lo']:+.3f}, {d['hi']:+.3f}] | {'yes' if d['excludes_zero'] else 'no'} | {d['n_experiments']} |")

L += ["", "## Files", "",
      "- `results/gate2_sensitivity.csv` every level with its interval and its denominators",
      "- `results/gate2_sensitivity_drops.csv` every paired drop from the random rung",
      "- `results/gate2_sensitivity_perexp.csv` the per-experiment values behind both units, at the 8-row cutoff", ""]

open(os.path.join(RES, "GATE2_SENSITIVITY.md"), "w").write("\n".join(L) + "\n")
print("\n".join(check))
print(f"wrote {len(rows_out)} level rows, {len(drops)} drop rows, {len(perexp_out)} per-experiment rows")
print(f"-> {os.path.normpath(os.path.join(RES, 'GATE2_SENSITIVITY.md'))}")
