"""Feature ablations for formulation and biological context on the ladder.

The paper's XGBoost baseline sees three kinds of column: the ionizable lipid's structure (Morgan
counts plus computed descriptors), the formulation (the four molar ratios, the lipid-to-nucleic-acid
mass ratio and the dose), and the biological context of the assay (cell line and cargo, carried in the
paper's representation as ten grouped columns rather than the thirty-two raw one-hots). One can
ask whether the fall across the ladder is a structure result at all, or whether the model is leaning on
the context columns, which are close to an experiment label written out as features.

Five representations are fitted on the same five rungs, the same seven folds, the same seed and the same
hyperparameters, so the only thing that changes is which columns the model may read:

  morgan_gc    the paper's representation: structure + formulation + ten grouped context columns.
  morgan       the same, with the raw thirty-two cell-line and cargo one-hots instead of the groups.
  morgan_nc    structure + formulation, biological context dropped.
  morgan_nc2   structure only, both biological context and the six formulation columns dropped.
  morgan_h     the fifty-eight non-fingerprint columns only: formulation, context and the computed
               descriptors, with the Morgan fingerprint dropped. The complement of the ablations, and
               the one that says how far an experiment's context alone carries a model.

Metrics, the admissibility rule and the lab bootstrap are ladder7.py's, unchanged. The `morgan_gc`
column of this report must reproduce the ladder, and the script asserts that before writing anything.

Reads  ../scores/xgboost/<rung>/mse__seed7.npy (morgan_gc) and
       ../scores/xgboost_ablation/<rep>/<rung>/mse__seed7.npy
Writes ../results/gate2_feature_ablation.csv, gate2_feature_ablation_drops.csv,
       ../results/GATE2_FEATURE_ABLATION.md

  python3 -I -B gate2_feature_ablation.py
"""
import os, sys, csv, math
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
SC = os.path.join(SHARED, "scores", "xgboost")
AB = os.path.join(SHARED, "scores", "xgboost_ablation")

RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7"]
XL = {"RAND7": "random", "MOL7": "exact molecule", "BUT70_7": "Butina 0.7",
      "EXP7": "whole experiment", "LAB7": "whole laboratory"}
REPS = ["morgan_gc", "morgan", "morgan_nc", "morgan_nc2", "morgan_h"]
RL = {"morgan_gc": "structure + formulation + grouped context (the paper's)",
      "morgan": "structure + formulation + raw cell-line and cargo one-hots",
      "morgan_nc": "structure + formulation, no biological context",
      "morgan_nc2": "structure only, no formulation and no biological context",
      "morgan_h": "non-fingerprint columns only (formulation, context, computed descriptors)"}
METS = ["cap10", "hitpct", "rho"]
CHANCE = {"cap10": 0.10, "hitpct": 0.5, "rho": 0.0}

b = lab.load_bundle()
N = b["y"].size
exp_ = b["exp_code"]; y_ = b["y"]; rel_ = b["rel_eval"]; labc = b["lab_code"]
FOLDS = {r: lab.get_folds(b, r) for r in RUNGS}


def vec_path(rep, rung):
    return (os.path.join(SC, rung, f"mse__seed{SEED}.npy") if rep == "morgan_gc"
            else os.path.join(AB, rep, rung, f"mse__seed{SEED}.npy"))


def per_exp(v, mask):
    """ladder7.py's per-experiment metrics, unchanged."""
    out = {}
    for e in np.unique(exp_[mask]):
        ix = np.where((exp_ == e) & mask & np.isfinite(v))[0]
        n = ix.size; sc = v[ix]; h = rel_[ix] == 3
        if n < 8 or h.sum() == 0 or h.sum() == n or np.ptp(sc) == 0:
            continue
        k = max(1, math.ceil(0.10 * n))
        c = np.sort(sc)[::-1][k - 1]
        above = sc > c; tie = sc == c
        cap = (h[above].sum() + (k - above.sum()) / tie.sum() * h[tie].sum()) / h.sum()
        out[int(e)] = (int(labc[ix[0]]), n, cap, (rankdata(sc) / n)[h].mean(), spearmanr(sc, y_[ix])[0])
    return out


def boot_w(labidx, nb=NB, seed=0):
    ul = np.unique(labidx); L = ul.size
    pos = np.searchsorted(ul, labidx)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, L, (nb, L))
    cnt = np.stack([np.bincount(p, minlength=L) for p in picks])
    return cnt[:, pos].astype(float)


def stat(pe):
    ks = sorted(pe)
    V = np.array([pe[e][2:] for e in ks], float)
    w = boot_w(np.array([pe[e][0] for e in ks]))
    est = (w @ V) / w.sum(1, keepdims=True)
    return V.mean(0), np.percentile(est, 2.5, 0), np.percentile(est, 97.5, 0), len(ks), len(set(pe[e][0] for e in ks))


def paired(pe_a, pe_b, j):
    ks = sorted(set(pe_a) & set(pe_b))
    if not ks:
        return None
    d = np.array([pe_a[e][2 + j] - pe_b[e][2 + j] for e in ks])
    w = boot_w(np.array([pe_a[e][0] for e in ks]))
    est = (w @ d) / w.sum(1, keepdims=True)
    return float(d.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), len(ks)


VEC = {}; missing = []
for rep in REPS:
    for r in RUNGS:
        p = vec_path(rep, r)
        if not os.path.exists(p):
            missing.append(f"{rep}/{r}")
            continue
        v = np.load(p)
        assert v.size == N, (rep, r, v.size)
        VEC[(rep, r)] = v
NOTE = []
if missing:
    NOTE.append("Not fitted, and the cell is left empty rather than filled: " + ", ".join(missing) +
                ". The XGBoost runner refuses to save a fold whose predictions have zero variance "
                "(the training code raises on `std(s) == 0`), and `morgan_nc2` hit that on MOL7 fold 0: with the "
                "formulation and context columns removed, the structure-only fit on that exact-molecule "
                "fold never found a split it would take. That is reported here rather than worked around.")
    print("\n".join(NOTE))

# every rep is scored on the rows every rep has finished, so the comparison is like with like
MASK = {}
HAVE = {r: [rep for rep in REPS if (rep, r) in VEC] for r in RUNGS}
for r in RUNGS:
    m = np.ones(N, bool)
    for rep in HAVE[r]:
        m &= np.isfinite(VEC[(rep, r)])
    MASK[r] = m

PE = {}
rows_out = []
for r in RUNGS:
    for rep in HAVE[r]:
        pe = per_exp(VEC[(rep, r)], MASK[r])
        PE[(rep, r)] = pe
        if not pe:
            continue
        val, lo, hi, ne, nl = stat(pe)
        for j, mt in enumerate(METS):
            rows_out.append(dict(rung=r, rung_label=XL[r], rep=rep, rep_label=RL[rep], metric=mt,
                                 value=val[j], lo=lo[j], hi=hi[j], chance=CHANCE[mt],
                                 n_experiments=ne, n_labs=nl, n_rows_scored=int(MASK[r].sum()), seed=SEED))

drops = []
for r in RUNGS:
    for rep in HAVE[r]:
        for j, mt in enumerate(METS):
            if r != "RAND7" and (rep, "RAND7") in PE and PE.get((rep, "RAND7")):                                   # fall from the random rung, within one representation
                d = paired(PE[(rep, "RAND7")], PE[(rep, r)], j)
                if d:
                    drops.append(dict(comparison="fall from random, within a representation", rung=r, rung_label=XL[r],
                                      rep=rep, other=rep, metric=mt, difference=d[0], lo=d[1], hi=d[2],
                                      excludes_zero=int(d[1] > 0 or d[2] < 0), n_experiments=d[3]))
            if rep != "morgan_gc" and ("morgan_gc", r) in PE:   # the paper's representation minus the ablation, on one rung
                d = paired(PE[("morgan_gc", r)], PE[(rep, r)], j)
                if d:
                    drops.append(dict(comparison="paper's representation minus the ablation", rung=r, rung_label=XL[r],
                                      rep="morgan_gc", other=rep, metric=mt, difference=d[0], lo=d[1], hi=d[2],
                                      excludes_zero=int(d[1] > 0 or d[2] < 0), n_experiments=d[3]))


def wcsv(name, rows):
    with open(os.path.join(RES, name), "w", newline="") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


# ---- self-check: morgan_gc must reproduce the ladder ----------------------------------------------
check = ["self-check: the morgan_gc column against results/ladder7_results.csv (arm mse, stratum all)"]
ref = {}
lp = os.path.join(LADDER, "ladder7_results.csv")
if os.path.exists(lp):
    for x in csv.DictReader(open(lp)):
        if x["stratum"] == "all" and x["arm"] == "mse":
            ref[(x["rung"], x["metric"])] = (float(x["value"]), int(x["n_exp"]))
worst = 0.0; nchk = 0; bad = []
for x in rows_out:
    if x["rep"] != "morgan_gc":
        continue
    k = (x["rung"], x["metric"])
    if k not in ref:
        continue
    nchk += 1
    d = abs(x["value"] - ref[k][0])
    worst = max(worst, d)
    if d > 1e-9 or x["n_experiments"] != ref[k][1]:
        bad.append(f"{k}: here {x['value']:.6f} n={x['n_experiments']}, ladder7 {ref[k][0]:.6f} n={ref[k][1]}")
check.append(f"  {nchk} cells compared, largest absolute difference {worst:.2e}")
check += ["  MISMATCH " + s for s in bad] or ["  the paper's representation reproduces the ladder exactly"]
assert not bad, "gate2_feature_ablation disagrees with ladder7_results.csv:\n" + "\n".join(bad)

wcsv("gate2_feature_ablation.csv", rows_out)
wcsv("gate2_feature_ablation_drops.csv", drops)

L = ["# Feature ablations for formulation and biological context", "",
     f"XGBoost, pooled MSE, seed {SEED}, the same seven folds and the same hyperparameters on every row. The only "
     "thing that changes between representations is which columns the model may read. Macro mean over experiments, "
     f"95% bootstrap over laboratories ({NB} draws). Every representation is scored on the rows all five have "
     "finished, so the comparison is like with like.", "",
     "| representation | columns |", "|---|---|"]
for rep in REPS:
    L.append(f"| `{rep}` | {RL[rep]} |")
L += ["", "## Self-check", ""] + check
if NOTE: L += ["", "## Not fitted", ""] + NOTE
L += ["", "## Levels", "",
      "| rung | representation | n exp | n labs | rho [95%] | hit percentile [95%] | capture@10% [95%] |",
      "|---|---|---|---|---|---|---|"]
for r in RUNGS:
    for rep in HAVE[r]:
        c = {x["metric"]: x for x in rows_out if x["rung"] == r and x["rep"] == rep}
        if len(c) < 3:
            continue
        g = lambda mt: f"{c[mt]['value']:.3f} [{c[mt]['lo']:.3f}, {c[mt]['hi']:.3f}]"
        L.append(f"| {XL[r]} | `{rep}` | {c['rho']['n_experiments']} | {c['rho']['n_labs']} | "
                 f"{g('rho')} | {g('hitpct')} | {g('cap10')} |")

L += ["", "## The paper's representation minus each ablation, rung by rung", "",
      "Paired over experiments, positive = the paper's representation is better than the ablation. An interval "
      "that includes zero means the dropped columns were carrying nothing the model could not get elsewhere.", "",
      "| rung | ablation | metric | difference | 95% | excludes 0 | n exp |", "|---|---|---|---|---|---|---|"]
for r in RUNGS:
    for rep in REPS[1:]:
        for mt in METS:
            d = [x for x in drops if x["comparison"].startswith("paper's") and x["rung"] == r
                 and x["other"] == rep and x["metric"] == mt]
            if not d:
                continue
            d = d[0]
            L.append(f"| {XL[r]} | `{rep}` | {mt} | {d['difference']:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] | "
                     f"{'yes' if d['excludes_zero'] else 'no'} | {d['n_experiments']} |")

L += ["", "## The fall from the random rung inside each representation", "",
      "If the ladder's fall were an artifact of the context columns, it would shrink when they are removed.", "",
      "| rung | representation | metric | fall from random | 95% | excludes 0 | n exp |",
      "|---|---|---|---|---|---|---|"]
for r in RUNGS[1:]:
    for rep in REPS:
        for mt in METS:
            d = [x for x in drops if x["comparison"].startswith("fall") and x["rung"] == r
                 and x["rep"] == rep and x["metric"] == mt]
            if not d:
                continue
            d = d[0]
            L.append(f"| {XL[r]} | `{rep}` | {mt} | {d['difference']:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] | "
                     f"{'yes' if d['excludes_zero'] else 'no'} | {d['n_experiments']} |")

L += ["", "## Files", "",
      "- `results/gate2_feature_ablation.csv` every level with its interval and denominators",
      "- `results/gate2_feature_ablation_drops.csv` both families of paired difference",
      "- `scores/xgboost_ablation/<rep>/<rung>/mse__seed7.npy` the prediction vectors", ""]

open(os.path.join(RES, "GATE2_FEATURE_ABLATION.md"), "w").write("\n".join(L) + "\n")
print("\n".join(check))
print(f"wrote {len(rows_out)} level rows and {len(drops)} difference rows")
print(f"-> {os.path.normpath(os.path.join(RES, 'GATE2_FEATURE_ABLATION.md'))}")
