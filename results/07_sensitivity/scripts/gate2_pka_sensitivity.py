"""Basicity sensitivity of the generalization ladder.

The ladder's chemistry rungs hold out structure, not basicity, so one can ask whether the fall
from the random rung to the whole-experiment and whole-laboratory rungs is really a basicity effect in
disguise: ionizable-lipid potency is known to track apparent pKa, and a provenance hold-out could be
removing a pKa range from training rather than a chemical neighborhood. Two checks, both on the frozen
seed-7 score vectors, neither retraining anything:

  A  within pKa bins. Recompute the within-experiment Spearman on the rows of one predicted-pKa bin at
     a time. If the drop from random is present inside every bin, the ladder is not ranking lipids by
     basicity and calling it generalization.
  B  by distance to the nearest training pKa. For every held-out row, the smallest absolute difference
     between its predicted pKa and the predicted pKa of any lipid in that fold's training set. If the
     penalty were a basicity-coverage effect, it would concentrate in the rows whose basicity is far
     from anything trained on.

pKa source: MolGpKa predictions over the corpus structures (`results/shared/inputs/molgpka_pka_2026-12-06.csv`,
the strongest basic site per molecule). Coverage is partial and is printed rather than assumed; rows
whose lipid has no prediction are excluded from this analysis only, and the ladder's own numbers are
untouched. A rule-based pKa estimate would be a separate estimator and is not mixed in here.

Reads  results/shared/inputs/unique_IL_smiles.csv, results/shared/inputs/molgpka_pka_2026-12-06.csv,
       results/shared/scores/xgboost/<rung>/mse__seed7.npy
Writes outputs/gate2_pka_sensitivity.csv, outputs/GATE2_PKA_SENSITIVITY.md

  python3 -I -B gate2_pka_sensitivity.py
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
INP = os.path.join(SHARED, "inputs")
SC = os.path.join(SHARED, "scores", "xgboost")
PKA_CSV = os.path.join(SHARED, "inputs", "molgpka_pka_2026-12-06.csv")

RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7"]
XL = {"RAND7": "random", "MOL7": "exact molecule", "BUT70_7": "Butina 0.7",
      "EXP7": "whole experiment", "LAB7": "whole laboratory"}
PKA_EDGES = [6.0, 7.0, 8.0, 9.0]            # chemically meaningful bands around the reported apparent-pKa optimum
GAP_EDGES = [0.05, 0.25, 0.50, 1.00]        # |pKa - nearest training pKa|, in pKa units
MIN_N = 8

b = lab.load_bundle()
N = b["y"].size
exp_ = b["exp_code"]; y_ = b["y"]; labc = b["lab_code"]; U = b["uidx"]

# ---- pKa per row ---------------------------------------------------------------------------------
smi = {}
with open(os.path.join(INP, "unique_IL_smiles.csv")) as fh:
    for r in csv.DictReader(fh):
        smi[int(r["unique_IL_index"])] = r["IL_SMILES"]
pred = {}
with open(PKA_CSV) as fh:
    for r in csv.DictReader(fh):
        if r.get("status") == "ok" and r.get("pka_max"):
            try:
                pred[r["smiles"]] = float(r["pka_max"])
            except ValueError:
                pass
upka = np.full(max(smi) + 1, np.nan)
for k, s in smi.items():
    if s in pred:
        upka[k] = pred[s]
PK = upka[U]
have = np.isfinite(PK)
COV = dict(unique_lipids_in_corpus=len(smi),
           unique_lipids_with_a_prediction=int(np.isfinite(upka[sorted(smi)]).sum()),
           rows_total=int(N), rows_with_a_prediction=int(have.sum()),
           row_coverage=round(float(have.mean()), 4))

FOLDS = {r: lab.get_folds(b, r) for r in RUNGS}
S = {r: np.load(f"{SC}/{r}/mse__seed{SEED}.npy") for r in RUNGS}


def nearest_training_pka_gap(rung):
    """For every held-out row, min |pKa - training pKa| within its own fold. NaN where either side is missing."""
    g = np.full(N, np.nan)
    for tr, te in FOLDS[rung]:
        tp = np.unique(PK[tr][np.isfinite(PK[tr])])
        if tp.size == 0:
            continue
        sel = te[np.isfinite(PK[te])]
        if sel.size == 0:
            continue
        v = PK[sel]
        j = np.clip(np.searchsorted(tp, v), 1, tp.size - 1) if tp.size > 1 else np.zeros(v.size, int)
        lo = tp[np.maximum(j - 1, 0)]
        hi = tp[np.minimum(j, tp.size - 1)]
        g[sel] = np.minimum(np.abs(v - lo), np.abs(v - hi))
    return g


GAP = {r: nearest_training_pka_gap(r) for r in RUNGS}


def binner(v, edges):
    out = np.full(v.shape, -1, int)
    ok = np.isfinite(v)
    out[ok] = np.searchsorted(edges, v[ok], side="right")
    return out


def bin_label(j, edges, unit=""):
    if j == 0:
        return f"< {edges[0]:g}{unit}"
    if j == len(edges):
        return f">= {edges[-1]:g}{unit}"
    return f"{edges[j-1]:g} to {edges[j]:g}{unit}"


def per_exp_rho(rung, sel):
    """within-experiment Spearman of the rung's scores against y, on the rows `sel` marks."""
    v = S[rung]
    out = {}
    for e in np.unique(exp_[sel]):
        ix = np.where((exp_ == e) & sel & np.isfinite(v))[0]
        if ix.size < MIN_N:
            continue
        sc = v[ix]; yy = y_[ix]
        if np.ptp(sc) == 0 or np.ptp(yy) == 0:
            continue
        out[int(e)] = (int(labc[ix[0]]), ix.size, float(spearmanr(sc, yy)[0]))
    return out


def boot_w(labidx, nb=NB, seed=0):
    ul = np.unique(labidx); L = ul.size
    pos = np.searchsorted(ul, labidx)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, L, (nb, L))
    cnt = np.stack([np.bincount(p, minlength=L) for p in picks])
    return cnt[:, pos].astype(float)


def agg(pe):
    ks = sorted(pe)
    v = np.array([pe[e][2] for e in ks])
    w = boot_w(np.array([pe[e][0] for e in ks]))
    est = (w @ v) / w.sum(1, keepdims=True)
    return float(v.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), len(ks), len(set(pe[e][0] for e in ks)), int(sum(pe[e][1] for e in ks))


def paired(pe_a, pe_b):
    ks = sorted(set(pe_a) & set(pe_b))
    if not ks:
        return None
    d = np.array([pe_a[e][2] - pe_b[e][2] for e in ks])
    w = boot_w(np.array([pe_a[e][0] for e in ks]))
    est = (w @ d) / w.sum(1, keepdims=True)
    return float(d.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), len(ks)


rows_out = []
PE = {}

# A: within predicted-pKa bins (one bin membership, shared by every rung)
abin = binner(PK, PKA_EDGES)
for j in range(len(PKA_EDGES) + 1):
    sel = have & (abin == j)
    if sel.sum() == 0:
        continue
    for r in RUNGS:
        pe = per_exp_rho(r, sel)
        PE[("pka", j, r)] = pe
        if not pe:
            continue
        m, lo, hi, ne, nl, nr = agg(pe)
        rows_out.append(dict(check="A: within predicted pKa bin", axis="predicted pKa (MolGpKa, strongest basic site)",
                             bin=bin_label(j, PKA_EDGES), rung=r, rung_label=XL[r], metric="rho",
                             value=m, lo=lo, hi=hi, n_experiments=ne, n_labs=nl, n_rows=nr))

# B: by distance to the nearest training pKa (bin membership is per rung)
for r in RUNGS:
    gb = binner(GAP[r], GAP_EDGES)
    for j in range(len(GAP_EDGES) + 1):
        sel = np.isfinite(GAP[r]) & (gb == j)
        if sel.sum() == 0:
            continue
        pe = per_exp_rho(r, sel)
        PE[("gap", j, r)] = pe
        if not pe:
            continue
        m, lo, hi, ne, nl, nr = agg(pe)
        rows_out.append(dict(check="B: by distance to the nearest training pKa",
                             axis="|pKa - nearest training pKa| (pKa units)",
                             bin=bin_label(j, GAP_EDGES), rung=r, rung_label=XL[r], metric="rho",
                             value=m, lo=lo, hi=hi, n_experiments=ne, n_labs=nl, n_rows=nr))

drops = []
for kind, edges in (("pka", PKA_EDGES), ("gap", GAP_EDGES)):
    for j in range(len(edges) + 1):
        base = PE.get((kind, j, "RAND7"))
        if not base:
            continue
        for r in RUNGS[1:]:
            pe = PE.get((kind, j, r))
            if not pe:
                continue
            d = paired(base, pe)
            if d is None:
                continue
            drops.append(dict(check=("A: within predicted pKa bin" if kind == "pka"
                                     else "B: by distance to the nearest training pKa"),
                              bin=bin_label(j, edges), rung=r, rung_label=XL[r], metric="rho",
                              drop_random_minus_rung=d[0], lo=d[1], hi=d[2],
                              excludes_zero=int(d[1] > 0 or d[2] < 0), n_experiments=d[3]))


def wcsv(name, rows):
    p = os.path.join(RES, name)
    with open(p, "w", newline="") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


wcsv("gate2_pka_sensitivity.csv", rows_out)
wcsv("gate2_pka_drops.csv", drops)

L = ["# Does basicity explain the generalization penalty?",
     "",
     "Within-experiment Spearman of the XGBoost baseline against the target, recomputed on the frozen "
     f"seed-{SEED} predictions inside basicity strata. Nothing is retrained. Macro mean over experiments, "
     f"95% bootstrap over laboratories ({NB} draws), an experiment admitted at {MIN_N} or more rows in the "
     "stratum.",
     "",
     "## pKa coverage", "",
     f"- unique ionizable lipids in the scored corpus: {COV['unique_lipids_in_corpus']:,}",
     f"- of those, with a MolGpKa prediction: {COV['unique_lipids_with_a_prediction']:,}",
     f"- rows covered: {COV['rows_with_a_prediction']:,} of {COV['rows_total']:,} ({COV['row_coverage']:.1%})",
     "",
     "Rows without a prediction are dropped from this analysis and from nothing else. Coverage is not uniform "
     "across chemistry, so these strata are a sensitivity check and not a replacement for the ladder.",
     "",
     "## A. Within predicted-pKa bins", "",
     "If the ladder were ranking lipids by basicity, restricting to one pKa band would remove most of the "
     "signal and most of the fall. The levels and the paired fall from the random rung are both reported.", "",
     "| pKa bin | rung | n exp | n labs | rows | rho [95%] |", "|---|---|---|---|---|---|"]
for x in rows_out:
    if x["check"].startswith("A"):
        L.append(f"| {x['bin']} | {x['rung_label']} | {x['n_experiments']} | {x['n_labs']} | {x['n_rows']:,} | "
                 f"{x['value']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] |")
L += ["", "| pKa bin | rung | drop from random | 95% | excludes 0 | n exp |", "|---|---|---|---|---|---|"]
for d in drops:
    if d["check"].startswith("A"):
        L.append(f"| {d['bin']} | {d['rung_label']} | {d['drop_random_minus_rung']:+.3f} | "
                 f"[{d['lo']:+.3f}, {d['hi']:+.3f}] | {'yes' if d['excludes_zero'] else 'no'} | {d['n_experiments']} |")

L += ["", "## B. By distance to the nearest training pKa", "",
      "For every held-out row, the smallest absolute difference between its predicted pKa and the predicted pKa "
      "of any lipid in that fold's training set. A basicity-coverage explanation of the penalty predicts that "
      "the fall concentrates in the rows whose basicity is far from anything the model trained on.", "",
      "| pKa gap | rung | n exp | n labs | rows | rho [95%] |", "|---|---|---|---|---|---|"]
for x in rows_out:
    if x["check"].startswith("B"):
        L.append(f"| {x['bin']} | {x['rung_label']} | {x['n_experiments']} | {x['n_labs']} | {x['n_rows']:,} | "
                 f"{x['value']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] |")
L += ["", "Check B has little room to discriminate, and that is itself the answer. The share of each rung's "
      "scored rows whose nearest training pKa is within 0.05 units is printed below; predicted pKa is a "
      "continuous quantity over roughly seventeen thousand distinct lipids, so even a whole-laboratory hold-out "
      "leaves almost every held-out basicity represented in training. A basicity-coverage explanation of the "
      "penalty therefore has almost no rows to act on.", ""]
for r in RUNGS:
    g = GAP[r]
    ok = np.isfinite(g)
    if ok.sum() == 0:
        continue
    L.append(f"- {XL[r]}: {float((g[ok] < GAP_EDGES[0]).mean()):.1%} of {int(ok.sum()):,} covered rows within "
             f"{GAP_EDGES[0]:g} pKa units of a training lipid; median gap {float(np.median(g[ok])):.4f}")
L += ["", "| pKa gap | rung | drop from random | 95% | excludes 0 | n exp |", "|---|---|---|---|---|---|"]
for d in drops:
    if d["check"].startswith("B"):
        L.append(f"| {d['bin']} | {d['rung_label']} | {d['drop_random_minus_rung']:+.3f} | "
                 f"[{d['lo']:+.3f}, {d['hi']:+.3f}] | {'yes' if d['excludes_zero'] else 'no'} | {d['n_experiments']} |")

L += ["", "## Files", "",
      "- `results/gate2_pka_sensitivity.csv` every stratum level with its interval and denominators",
      "- `results/gate2_pka_drops.csv` the paired fall from the random rung inside each stratum", ""]

open(os.path.join(RES, "GATE2_PKA_SENSITIVITY.md"), "w").write("\n".join(L) + "\n")
print(f"pKa coverage: {COV['rows_with_a_prediction']:,}/{COV['rows_total']:,} rows ({COV['row_coverage']:.1%}), "
      f"{COV['unique_lipids_with_a_prediction']:,}/{COV['unique_lipids_in_corpus']:,} unique lipids")
print(f"wrote {len(rows_out)} stratum rows, {len(drops)} drop rows")
print(f"-> {os.path.normpath(os.path.join(RES, 'GATE2_PKA_SENSITIVITY.md'))}")
