"""GENERALIZATION_ANALYSIS COPY (paths only; reads ../scores and writes ../results). Ladder-7 analysis: XGBoost MSE / lam (B=6000), LiON, AGILE and scrambled-target controls on the seven-fold rungs, from the per-fold caches (works on PARTIAL runs). Writes results/ladder7_*.csv and
results/LADDER7_REPORT.md (every number in them is computed here; nothing is typed). 
Vectors: XGBoost arms from results/shared/scores/xgboost/<rung>/<arm>__seed7.npy; published arms from results/shared/scores/published/<rung>/<arm>__seed7/fold<i>.npy.
COMMON ROWS: for each rung the metrics of ALL primary arms are computed on the rows of the folds that every primary arm has finished, so partial runs compare like with like (and the complete run uses every row).
Metrics per experiment (live_ladder.py definitions): cap10 = share of the experiment's hits (top 10% of its rows, rel_eval==3) inside the model's top ceil(10%) of the SCORED rows, expected value under random tie-breaking at the cut (chance .10; live_ladder.py broke ties by row order); hitpct = mean percentile of its hits in
the model's ranking (chance .5); rho = within-experiment Spearman with the z target (chance 0). Experiments with < 8 scored rows, no hit, all hits, or constant scores are skipped. Macro mean over experiments; 95% bootstrap over
LABS (labs resampled with replacement, experiments kept; 1000 draws; the same resample is used for both arms of a paired difference). 1 partition seed, 1 model seed (7): intervals cover lab sampling only.
   python -I -B ladder7.py [--suffix _prelim]"""
import os, sys, re, csv, math, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          # results/
SHARED = os.path.join(ROOT_DIR, "shared"); sys.path.insert(0, os.path.join(SHARED, "code"))              # lab.py, inputs/, scores/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"); os.makedirs(OUT, exist_ok=True)
LADDER = os.path.join(ROOT_DIR, "04_ladder", "outputs"); MATCHED = os.path.join(ROOT_DIR, "05_matched_chemistry", "outputs")
import lab
from scipy.stats import rankdata, spearmanr
ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default=""); ap.add_argument("--nb", type=int, default=1000); A = ap.parse_args()
REP = "morgan_gc"; SEED = 7; NB = A.nb; SUF = A.suffix; RES = OUT; SC = os.path.join(SHARED, "scores")
RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7"]          # the five-rung ladder (no Butina 0.6 rung and no publication rung, for consistency across arms)
XL = {"RAND7": "random", "MOL7": "exact molecule", "BUT60_7": "Butina 0.6", "BUT70_7": "Butina 0.7", "EXP7": "whole experiment", "PUB7": "whole publication", "LAB7": "whole lab"}
PRIMARY = ["mse", "lam_B=6000", "pub_lion", "pub_agile_mordred"]; SECONDARY = ["lam_B=6000,rel=eval", "ranknet_B=6000,wmode=one,top_frac=0", "mse_ew=1", "lamx_pp=1", "lamx_gain=0,disc=0,idcg=1", "lamx_gain=0,disc=0,idcg=1,pp=1", "lam_B=6000,mse_lam=0.3", "lam_B=6000,mse_lam=0.7", "listnet_target=yexp,tau=1.0", "hln_w=hit,tau=1.0,ce=exp", "ranknet_B=6000,wmode=toprank", "wmse_topw=3.0", "xlap_mu=2,bal=1", "listnet_target=yexp,tau=0.5", "listnet_target=yexp,tau=2.0"]; CONTROLS = ["pub_lion_scr", "pub_agile_mordred_scr"]     # the descriptor-free AGILE arm was dropped (not faithful to the source recipe)
# SECONDARY arms do not define the common-rows mask (a lagging arm must not shrink every comparison); each is scored on (common primary rows) AND (its own finished folds).
if os.environ.get("LADDER7_XGB_ONLY"):            # XGBoost-only analysis on FULL folds: the common-rows mask then ignores the (partial) published-model arms; used to compare loss variants while LiON / AGILE are still running
    PRIMARY = ["mse", "lam_B=6000"]; CONTROLS = []
ARMS_T = PRIMARY + SECONDARY
AL = {"mse": "pooled MSE (XGBoost)", "lam_B=6000": "lam B=6000 (XGBoost)", "pub_lion": "LiON recipe (chemprop)", "pub_agile": "AGILE (fine-tuned)", "lam_B=6000,rel=eval": "lam, trained on top-10% hit labels (XGBoost)", "ranknet_B=6000,wmode=one,top_frac=0": "pairwise rank loss, no top weighting (XGBoost)", "mse_ew=1": "MSE, experiment-equal weights (XGBoost)", "lamx_pp=1": "lam + position-gap term (R20 variant pp=1)", "lamx_gain=0,disc=0,idcg=1": "lam without gain or discount weights (R20 variant)", "lamx_gain=0,disc=0,idcg=1,pp=1": "lam without gain/discount, + gap term (R20 variant)", "lam_B=6000,mse_lam=0.3": "lam blended with MSE (30% rank share)", "lam_B=6000,mse_lam=0.7": "lam blended with MSE (70% rank share)", "listnet_target=yexp,tau=1.0": "ListNet (listwise, exp-y target)", "hln_w=hit,tau=1.0,ce=exp": "Hit-ListNet (listwise, hit target)", "ranknet_B=6000,wmode=toprank": "RankNet, top-weighted pairs", "wmse_topw=3.0": "MSE, top-decile weight 4", "xlap_mu=2,bal=1": "lam + cross-lab Laplacian (xlap)", "listnet_target=yexp,tau=0.5": "ListNet exp-y target, tau 0.5", "listnet_target=yexp,tau=2.0": "ListNet exp-y target, tau 2.0", "pub_agile_mordred": "AGILE (graph encoder + 813 Mordred descriptors)", "pub_agile_mordred_scr": "AGILE (graph + Mordred), scrambled target", "pub_lion_scr": "LiON, scrambled target", "pub_agile_scr": "AGILE, scrambled target"}
METS = ["cap10", "hitpct", "rho"]; CHANCE = {"cap10": 0.10, "hitpct": 0.5, "rho": 0.0}
b = lab.load_bundle(); N = b["y"].size; exp_ = b["exp_code"]; y_ = b["y"]; rel_ = b["rel_eval"]; labc = b["lab_code"]; U = b["uidx"]
n_ils = {int(e): len(np.unique(U[exp_ == e])) for e in np.unique(exp_)}; FORM_MAX = 10
def slug(arm): return re.sub(r"[^A-Za-z0-9=,._+-]", "_", arm).replace(":", "@")
SIGNOW = lab.folds7_signature()
FOLDS = {r: lab.get_folds(b, r) for r in RUNGS if os.path.exists(os.path.join(lab.CACHE, "folds7.npz")) and r in lab.PROTOCOLS7}
def load_vec(arm, rung):
    """-> (vector with NaN where not scored, sorted list of finished folds) or None"""
    v = np.full(N, np.nan)
    if not arm.startswith("pub_"):
        f = f"{SC}/xgboost/{rung}/{arm}__seed{SEED}.npy"
        if not os.path.exists(f): return None
        v = np.load(f)
    else:
        d = f"{SC}/published/{rung}/{slug(arm)}__seed{SEED}"; any_ = False
        for k, (tr, te) in enumerate(FOLDS[rung]):
            f = f"{d}/fold{k}.npy"
            if os.path.exists(f) and os.path.exists(f[:-4] + ".sig") and open(f[:-4] + ".sig").read().strip() == SIGNOW:
                s = np.load(f); assert s.shape == te.shape, (arm, rung, k); v[te] = s; any_ = True
        if not any_: return None
    done = [k for k, (tr, te) in enumerate(FOLDS[rung]) if np.isfinite(v[te]).all()]
    return (v, done) if done else None
def per_exp(v, mask, allow_const=False):
    out = {}
    for e in np.unique(exp_[mask]):
        ix = np.where((exp_ == e) & mask & np.isfinite(v))[0]; n = ix.size; sc = v[ix]; h = rel_[ix] == 3
        if n < 8 or h.sum() == 0 or h.sum() == n or (np.ptp(sc) == 0 and not allow_const): continue      # allow_const: a scrambled-target control may output one constant (null model = ties = chance)
        k = max(1, math.ceil(0.10 * n)); c = np.sort(sc)[::-1][k - 1]; above = sc > c; tie = sc == c        # capture under RANDOM tie-breaking at the cut: hits strictly above the k-th score count fully, hits tied
        cap = (h[above].sum() + (k - above.sum()) / tie.sum() * h[tie].sum()) / h.sum()                     # with it count (k - #above)/#tied each; no dependence on row order (XGBoost scores tie for identical inputs)
        out[int(e)] = (int(labc[ix[0]]), n, cap, (rankdata(sc) / n)[h].mean(), (0.0 if np.ptp(sc) == 0 else spearmanr(sc, y_[ix])[0]))
    return out
def boot_w(labidx, nb=NB, seed=0):
    ul = np.unique(labidx); L = ul.size; pos = np.searchsorted(ul, labidx); rng = np.random.default_rng(seed)
    picks = rng.integers(0, L, (nb, L)); cnt = np.stack([np.bincount(p, minlength=L) for p in picks]); return cnt[:, pos].astype(float)   # (nb, n_exp)
def stat(vals, labs_):
    """vals (n, m) per-experiment metrics -> point, lo, hi (each (m,)), n_labs"""
    vals = np.asarray(vals, float)
    if vals.shape[0] == 0: return None
    w = boot_w(np.asarray(labs_)); est = (w @ vals) / w.sum(1, keepdims=True)
    return vals.mean(0), np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0), np.unique(labs_).size
VEC = {}; DONE = {}; MASK = {}; PE = {}
for r in FOLDS:
    for a in PRIMARY + SECONDARY + CONTROLS:
        t = load_vec(a, r)
        if t: VEC[(a, r)] = t[0]; DONE[(a, r)] = t[1]
    prim = [a for a in PRIMARY if (a, r) in VEC]
    if not prim: continue
    common = sorted(set.intersection(*[set(DONE[(a, r)]) for a in prim]))
    m = np.zeros(N, bool)
    for k in common: m[FOLDS[r][k][1]] = True
    MASK[r] = (m, common, prim)
    for a in prim: PE[(a, r)] = per_exp(VEC[(a, r)], m)
    for a in SECONDARY:
        if (a, r) in VEC:
            mm_ = np.zeros(N, bool)
            for k in DONE[(a, r)]: mm_[FOLDS[r][k][1]] = True
            PE[(a, r)] = per_exp(VEC[(a, r)], m & mm_)
status_rows = []
for r in FOLDS:
    for a in PRIMARY + SECONDARY + CONTROLS:
        status_rows.append(dict(rung=r, arm=a, folds_done=",".join(map(str, DONE.get((a, r), []))), n_folds_done=len(DONE.get((a, r), [])), common_folds=",".join(map(str, MASK[r][1])) if r in MASK else ""))
EXPECT_EPOCHS = {"pub_lion": 40, "pub_lion_scr": 40, "pub_agile_mordred": 30, "pub_agile_mordred_scr": 30}     # the source settings (LiON repo default 40; AGILE config_finetune.yaml 30)
def read_elog():
    out = []; ep_ = os.path.join(SC, "published", "epochlog.tsv")
    if os.path.exists(ep_):
        for l in open(ep_).read().splitlines():
            p = l.split("\t")
            if len(p) < 14 or p[2] not in lab.PROTOCOLS7: continue
            out.append(dict(arm=p[0], rung=p[2], seed=p[3], fold=p[4], attempt=p[5], n_fit=p[6], n_val=p[7], n_test=p[8], n_epochs=p[9], best_epoch=p[10], best_val_rmse=p[11], first_val_rmse=p[12], last_val_rmse=p[13]))
    return out
elog = read_elog(); cfg_msgs = []
for a_, ee in EXPECT_EPOCHS.items():                # CONFIG GATE: every finished fold of a published arm must have an epoch log entry with the source epoch count (a mix of 20- and 40-epoch folds cannot be labelled FINAL)
    for r_ in FOLDS:
        if (a_, r_) not in DONE: continue
        rows_ = [x for x in elog if x["arm"] == a_ and x["rung"] == r_]; logged = {int(x["fold"]) for x in rows_ if x["fold"] != ""}
        miss = [k for k in DONE[(a_, r_)] if k not in logged]; wrong = sorted({int(x["n_epochs"]) for x in rows_ if x["n_epochs"] != "" and int(x["n_epochs"]) != ee})
        if miss or wrong: cfg_msgs.append(f"{a_} on {r_}: folds without an epoch log {miss}; epoch counts other than the source's {ee}: {wrong}")
ctl_ok = all(len(DONE.get((c_, "EXP7"), [])) >= 3 for c_ in CONTROLS)
final = all(len(DONE.get((a, r), [])) == 7 for r in FOLDS for a in PRIMARY if r in ("RAND7", "MOL7", "BUT70_7", "EXP7", "LAB7")) and ctl_ok and not cfg_msgs
STAT = "FINAL (all 7 folds of every primary arm on the five rungs, controls complete, source epoch counts verified)" if final else ("PRELIMINARY (partial folds; every cell states its n)" + ("; scrambled controls incomplete (3 folds each needed)" if not ctl_ok else "") + ("; CONFIG CHECK FAILED: " + "; ".join(cfg_msgs) if cfg_msgs else ""))
if os.environ.get("LADDER7_XGB_ONLY"): STAT = "XGBOOST-ONLY ANALYSIS on full folds (published models excluded; a loss-variant comparison, not the final report)"; final = False
STATUS_LABEL = "xgboost_only_full_folds_seed7" if os.environ.get("LADDER7_XGB_ONLY") else ("final" if final else "preliminary")     # status column of every CSV row: published-model runs say preliminary until all folds are in; the XGBoost-only analysis is complete on all seven folds (a single model seed)
def wcsv(name, rows):
    if not rows: open(os.path.join(RES, name + SUF + ".csv"), "w").write(""); return
    with open(os.path.join(RES, name + SUF + ".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---- 1 results (all experiments) + stratified
res = []; strat = []; perexp = []
for r in MASK:
    m, common, prim = MASK[r]
    for a in prim + [x for x in SECONDARY if (x, r) in PE] + [c for c in CONTROLS if (c, r) in VEC]:
        if a in SECONDARY:
            pe = PE[(a, r)]; fd = sorted(set(common) & set(DONE[(a, r)])); rows_scored = int(sum(FOLDS[r][k][1].size for k in fd))
        elif a in CONTROLS:
            mm = np.zeros(N, bool)
            for k in DONE[(a, r)]: mm[FOLDS[r][k][1]] = True
            pe = per_exp(VEC[(a, r)], mm, allow_const=True); rows_scored = int(mm.sum()); fd = DONE[(a, r)]
        else:
            pe = PE[(a, r)]; rows_scored = int(m.sum()); fd = common
        for e, (l, n, c, hpv, rh) in pe.items():
            perexp.append(dict(rung=r, arm=a, experiment=b["exp_names"][e], lab=b["lab_names"][l], n_rows_scored=n, n_unique_ILs=n_ils[e], formulation_screen=int(n_ils[e] <= FORM_MAX), cap10=c, hitpct=hpv, rho=rh))
        for stratum, sel in (("all", lambda e: True), ("formulation_screen(<=10 ILs)", lambda e: n_ils[e] <= FORM_MAX), ("structure_screen(>10 ILs)", lambda e: n_ils[e] > FORM_MAX)):
            ks = [e for e in pe if sel(e)]
            if not ks: continue
            V = np.array([pe[e][2:] for e in ks]); s = stat(V, [pe[e][0] for e in ks])
            for j, mt in enumerate(METS):
                row = dict(status=STATUS_LABEL, rung=r, arm=a, stratum=stratum, metric=mt, value=s[0][j], lo=s[1][j], hi=s[2][j], n_exp=len(ks), n_labs=s[3], folds_used=",".join(map(str, fd)), n_folds_used=len(fd), n_rows_scored=rows_scored, seed=SEED)
                (res if stratum == "all" else strat).append(row)
wcsv("ladder7_results", res); wcsv("ladder7_stratified", strat); wcsv("ladder7_per_experiment", perexp); wcsv("ladder7_status", status_rows)
RV = {(x["rung"], x["arm"], x["metric"]): x for x in res}
# ---- 2 paired differences and drops (experiments common to both arms; same lab resample)
pairs = [("lam_B=6000", "mse"), ("lam_B=6000", "pub_lion"), ("lam_B=6000", "pub_agile"), ("mse", "pub_lion"), ("mse", "pub_agile"), ("pub_lion", "pub_agile"), ("lam_B=6000", "pub_agile_mordred"), ("mse", "pub_agile_mordred"), ("pub_lion", "pub_agile_mordred"), ("pub_agile_mordred", "pub_agile"), ("lam_B=6000,rel=eval", "mse"), ("lam_B=6000,rel=eval", "lam_B=6000"), ("ranknet_B=6000,wmode=one,top_frac=0", "mse"), ("ranknet_B=6000,wmode=one,top_frac=0", "lam_B=6000"), ("mse_ew=1", "mse"), ("lam_B=6000", "mse_ew=1"), ("ranknet_B=6000,wmode=one,top_frac=0", "mse_ew=1"), ("lamx_pp=1", "mse"), ("lamx_pp=1", "lam_B=6000"), ("lamx_gain=0,disc=0,idcg=1", "mse"), ("lamx_gain=0,disc=0,idcg=1", "lam_B=6000"), ("lamx_gain=0,disc=0,idcg=1,pp=1", "mse"), ("lamx_gain=0,disc=0,idcg=1,pp=1", "lam_B=6000"), ("lam_B=6000,mse_lam=0.3", "mse"), ("lam_B=6000,mse_lam=0.3", "lam_B=6000"), ("lam_B=6000,mse_lam=0.7", "mse"), ("lam_B=6000,mse_lam=0.7", "lam_B=6000"), ("listnet_target=yexp,tau=1.0", "mse"), ("listnet_target=yexp,tau=1.0", "lam_B=6000"), ("hln_w=hit,tau=1.0,ce=exp", "mse"), ("hln_w=hit,tau=1.0,ce=exp", "lam_B=6000"), ("ranknet_B=6000,wmode=toprank", "mse"), ("ranknet_B=6000,wmode=toprank", "lam_B=6000"), ("wmse_topw=3.0", "mse"), ("wmse_topw=3.0", "lam_B=6000"), ("xlap_mu=2,bal=1", "mse"), ("xlap_mu=2,bal=1", "lam_B=6000"), ("listnet_target=yexp,tau=1.0", "lam_B=6000"), ("listnet_target=yexp,tau=0.5", "mse"), ("listnet_target=yexp,tau=2.0", "mse")]
par = []
DEFS = {"level": "estimate = metric(arm_A) minus metric(arm_B), same rung, same experiments",
        "drop_from_random": "estimate = metric(arm_A on RAND7) minus metric(arm_A on this rung); arm_B is the reference rung RAND7, not a model; positive = worse than random",
        "butina70_minus_experiment": "estimate = metric(arm_A on Butina 0.7) minus metric(arm_A on whole experiment), same experiments; arm_B holds the minuend rung BUT70_7; positive = lower on the whole-experiment rung than on Butina 0.7",
        "experiment_minus_lab": "estimate = metric(arm_A on whole experiment) minus metric(arm_A on whole lab), same experiments; arm_B holds the reference rung EXP7; positive = lower on the lab rung than on the experiment rung",
        "drop_difference(A_drop-B_drop)": "estimate = drop(arm_A) minus drop(arm_B), drop = metric(RAND7) minus metric(rung); negative = arm_A falls less than arm_B"}
def pair_row(kind, rung, A_, B_, metric, d, labs_):
    s = stat(d.reshape(-1, 1), labs_)
    return dict(kind=kind, rung=rung, arm_A=A_, arm_B=B_, metric=metric, estimate=s[0][0], lo=s[1][0], hi=s[2][0], excludes_zero=int(s[1][0] > 0 or s[2][0] < 0), n_exp=len(d), n_labs=s[3], definition=DEFS[kind], status=STATUS_LABEL)
for r in MASK:
    for A_, B_ in pairs:
        if (A_, r) not in PE or (B_, r) not in PE: continue
        ks = sorted(set(PE[(A_, r)]) & set(PE[(B_, r)]))
        if not ks: continue
        for j, mt in enumerate(METS):
            d = np.array([PE[(A_, r)][e][2 + j] - PE[(B_, r)][e][2 + j] for e in ks]); par.append(pair_row("level", r, A_, B_, mt, d, [PE[(A_, r)][e][0] for e in ks]))
drops = []
if "RAND7" in MASK:
    for a in ARMS_T:
        for r in MASK:
            if r == "RAND7" or (a, r) not in PE or (a, "RAND7") not in PE: continue
            ks = sorted(set(PE[(a, r)]) & set(PE[(a, "RAND7")]))
            for j, mt in enumerate(METS):
                if not ks: continue
                d = np.array([PE[(a, "RAND7")][e][2 + j] - PE[(a, r)][e][2 + j] for e in ks]); x = pair_row("drop_from_random", r, a, "RAND7", mt, d, [PE[(a, r)][e][0] for e in ks]); drops.append(x)
    for r in MASK:
        if r == "RAND7": continue
        for A_, B_ in pairs:
            if not all((x, r) in PE and (x, "RAND7") in PE for x in (A_, B_)): continue
            ks = sorted(set(PE[(A_, r)]) & set(PE[(B_, r)]) & set(PE[(A_, "RAND7")]) & set(PE[(B_, "RAND7")]))
            for j, mt in enumerate(METS):
                if not ks: continue
                d = np.array([(PE[(A_, "RAND7")][e][2 + j] - PE[(A_, r)][e][2 + j]) - (PE[(B_, "RAND7")][e][2 + j] - PE[(B_, r)][e][2 + j]) for e in ks])
                par.append(pair_row("drop_difference(A_drop-B_drop)", r, A_, B_, mt, d, [PE[(A_, r)][e][0] for e in ks]))
for a_ in ARMS_T:                                          # Butina 0.7 minus whole experiment, within each arm (the fall beyond a chemistry-only cluster hold-out)
    if (a_, "BUT70_7") in PE and (a_, "EXP7") in PE:
        ks = sorted(set(PE[(a_, "BUT70_7")]) & set(PE[(a_, "EXP7")]))
        for j, mt in enumerate(METS):
            if ks: drops.append(pair_row("butina70_minus_experiment", "EXP7", a_, "BUT70_7", mt, np.array([PE[(a_, "BUT70_7")][e][2 + j] - PE[(a_, "EXP7")][e][2 + j] for e in ks]), [PE[(a_, "EXP7")][e][0] for e in ks]))
for a_ in ARMS_T:                                          # whole experiment minus whole lab, within each arm (is there a further fall at the lab rung?)
    if (a_, "EXP7") in PE and (a_, "LAB7") in PE:
        ks = sorted(set(PE[(a_, "EXP7")]) & set(PE[(a_, "LAB7")]))
        for j, mt in enumerate(METS):
            if ks: drops.append(pair_row("experiment_minus_lab", "LAB7", a_, "EXP7", mt, np.array([PE[(a_, "EXP7")][e][2 + j] - PE[(a_, "LAB7")][e][2 + j] for e in ks]), [PE[(a_, "LAB7")][e][0] for e in ks]))
wcsv("ladder7_paired", par + drops)
# ---- 3 controls
ctl = []
for c in CONTROLS:
    real = c[:-4]
    for r in MASK:
        if (c, r) not in VEC: continue
        mm = np.zeros(N, bool)
        for k in DONE[(c, r)]: mm[FOLDS[r][k][1]] = True
        pc = per_exp(VEC[(c, r)], mm, allow_const=True); pr = per_exp(VEC[(real, r)], mm) if (real, r) in VEC else {}
        ks = sorted(pc)
        if not ks: continue
        V = np.array([pc[e][2:] for e in ks]); s = stat(V, [pc[e][0] for e in ks])
        kr = sorted(set(ks) & set(pr)); sr = stat(np.array([pr[e][2:] for e in kr]), [pr[e][0] for e in kr]) if kr else None
        for j, mt in enumerate(METS):
            ctl.append(dict(control=c, rung=r, metric=mt, value=s[0][j], lo=s[1][j], hi=s[2][j], chance=CHANCE[mt], interval_includes_chance=int(s[1][j] <= CHANCE[mt] <= s[2][j]), n_exp=len(ks), folds=",".join(map(str, DONE[(c, r)])),
                            real_arm_same_rows=(sr[0][j] if sr else ""), n_exp_real=len(kr)))
wcsv("ladder7_controls", ctl)
# ---- 4 epoch-selection diagnostics
wcsv("ladder7_epochlog", elog)
epsum = []
for a in sorted({x["arm"] for x in elog}):
    for r in sorted({x["rung"] for x in elog if x["arm"] == a}):
        z = [x for x in elog if x["arm"] == a and x["rung"] == r and x["best_epoch"] != ""]
        if not z: continue
        be = np.array([int(x["best_epoch"]) for x in z]); ne = np.array([int(x["n_epochs"]) for x in z])
        epsum.append(dict(arm=a, rung=r, n_fits=len(z), median_best_epoch=float(np.median(be)), min_best_epoch=int(be.min()), max_best_epoch=int(be.max()), n_epochs_min=int(ne.min()), n_epochs_max=int(ne.max()), share_best_epoch_le2=float(np.mean(be <= 2)), n_best_at_last_epoch=int(np.sum(be == ne))))
wcsv("ladder7_epoch_summary", epsum)
coll = []; cp_ = os.path.join(SC, "published", "collapsed.tsv")
if os.path.exists(cp_):
    for l in open(cp_).read().splitlines():
        p = l.split("\t")
        if len(p) >= 6 and p[2] in lab.PROTOCOLS7: coll.append(dict(arm=p[0], rung=p[2], seed=p[3], fold=p[4], event=p[5]))
wcsv("ladder7_collapsed", coll)
# ---- 5 report
def fm(x, d=3): return f"{x:.{d}f}"
def cell(r, a, mt):
    x = RV.get((r, a, mt)); return "-" if not x else f"{fm(x['value'])} [{fm(x['lo'])},{fm(x['hi'])}] n={x['n_exp']}"
L = [f"# Ladder-7 report ({SUF.strip('_') or 'current'})", "",
     f"STATUS: {STAT}. Generated by `results/04_ladder/scripts/ladder7.py`; every number below is computed from the CSVs it writes (`results/ladder7_*{SUF}.csv`); nothing is typed by hand.", "",
     "## Design", "Corpus data/ (52,543 in-vitro rows, 70 experiments, 27 labs; experiments with a hit and at least 8 scored rows are scored). Representation `morgan_gc`. Target = within-experiment z. Hit = top 10% of an experiment's rows. "
     "Seven group-disjoint folds per rung (partition seed 0): test = fold k, validation = one other whole fold (0.4 to 1.5 x N/7 rows; the validation role is spread over folds so no fold is excluded from all training), train = the other five. Realized fractions: `ladder7_fold_fractions.csv` (in `inputs/`). "
     "XGBoost arms (pooled MSE, lam B=6000) train on the train folds with fixed settings and no early stopping; LiON (chemprop 1.7.0, source settings: depth 4, dropout 0.1, FFN 3 layers, MPN hidden 600, FFN hidden 300, batch 50, MSE, 40 epochs, `morgan_count` + formulation/context inputs; a PRELIMINARY first wave used 20 epochs and FFN hidden 600 and is superseded: the epochs actually run are in `ladder7_epoch_summary.csv`) and AGILE (label-free pretrained graph encoder fine-tuned for 30 epochs, with the 813 Mordred descriptors of its own fine-tuning set plus our formulation/dose/context columns as additional inputs) train on the train folds and keep the best epoch by validation RMSE. "
     "Every arm sees identical train/test rows. 1 partition seed and 1 model seed (7). Interval = 95% bootstrap over labs (1000 draws), so it covers lab sampling only, not seed noise.", ""]
L += ["## Coverage (folds finished per arm and rung)", "| rung | " + " | ".join(AL[a] for a in PRIMARY + SECONDARY + CONTROLS) + " | common folds used |", "|---" * (len(PRIMARY + SECONDARY + CONTROLS) + 2) + "|"]
for r in FOLDS:
    if not any((a, r) in VEC for a in PRIMARY + SECONDARY + CONTROLS): continue
    L.append(f"| {XL[r]} ({r}) | " + " | ".join(f"{len(DONE.get((a, r), []))}/7" for a in PRIMARY + SECONDARY + CONTROLS) + f" | {len(MASK[r][1]) if r in MASK else 0}/7 |")
for mt, title in (("hitpct", "Hit percentile (chance 0.5)"), ("cap10", "Capture of hits in the model's top 10% of rows (chance 0.10)"), ("rho", "Within-experiment Spearman rho (chance 0)")):
    L += ["", f"## {title}: value [95% lab-bootstrap], n experiments", "| rung | " + " | ".join(AL[a] for a in ARMS_T) + " |", "|---" * (len(ARMS_T) + 1) + "|"]
    for r in MASK: L.append(f"| {XL[r]} | " + " | ".join(cell(r, a, mt) for a in ARMS_T) + " |")
dd = [x for x in drops if x["metric"] == "hitpct" and x["kind"] == "drop_from_random"]
if dd:
    L += ["", "## Hit-percentile drop from the random rung (random minus rung; positive = worse than random), paired over the same experiments", "| rung | " + " | ".join(AL[a] for a in ARMS_T) + " |", "|---" * (len(ARMS_T) + 1) + "|"]
    for r in MASK:
        if r == "RAND7": continue
        L.append(f"| {XL[r]} | " + " | ".join((lambda x: "-" if not x else f"{x[0]['estimate']:+.3f} [{x[0]['lo']:+.3f},{x[0]['hi']:+.3f}] n={x[0]['n_exp']}")([y for y in dd if y["rung"] == r and y["arm_A"] == a]) for a in ARMS_T) + " |")
L += ["", "## Paired level differences, hit percentile (A minus B; same experiments, same lab resample)", "| rung | comparison | diff [95% lab-bootstrap] | interval excludes 0 | n exp |", "|---|---|---|---|---|"]
for x in par:
    if x["kind"] == "level" and x["metric"] == "hitpct": L.append(f"| {XL[x['rung']]} | {AL[x['arm_A']]} minus {AL[x['arm_B']]} | {x['estimate']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}] | {'yes' if x['excludes_zero'] else 'no'} | {x['n_exp']} |")
L += ["", "## Paired drop differences, hit percentile ((A drop) minus (B drop); negative = A falls less)", "| rung | comparison | diff [95%] | excludes 0 | n exp |", "|---|---|---|---|---|"]
for x in par:
    if x["kind"].startswith("drop_difference") and x["metric"] == "hitpct": L.append(f"| {XL[x['rung']]} | {AL[x['arm_A']]} vs {AL[x['arm_B']]} | {x['estimate']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}] | {'yes' if x['excludes_zero'] else 'no'} | {x['n_exp']} |")
L += ["", "## Made-to-fail controls (targets permuted inside each training experiment; the arm must score near chance)", "| control | rung | metric | value [95%] | chance | interval includes chance | n exp | folds | real arm, same rows |", "|---|---|---|---|---|---|---|---|---|"]
for x in ctl: L.append(f"| {AL[x['control']]} | {XL[x['rung']]} | {x['metric']} | {x['value']:.3f} [{x['lo']:.3f},{x['hi']:.3f}] | {x['chance']} | {'yes' if x['interval_includes_chance'] else 'no'} | {x['n_exp']} | {x['folds']} | {('%.3f' % x['real_arm_same_rows']) if x['real_arm_same_rows'] != '' else '-'} |")
L += ["", f"## Formulation-screen versus structure-screen experiments (hit percentile; screens = at most {FORM_MAX} unique ionizable lipids in the experiment; a rough label, not a verified screen type)", "| rung | arm | formulation screens | structure screens |", "|---|---|---|---|"]
SV = {(x["rung"], x["arm"], x["stratum"]): x for x in strat if x["metric"] == "hitpct"}
for r in MASK:
    for a in ARMS_T:
        f_ = SV.get((r, a, "formulation_screen(<=10 ILs)")); s_ = SV.get((r, a, "structure_screen(>10 ILs)"))
        L.append(f"| {XL[r]} | {AL[a]} | " + ("-" if not f_ else f"{f_['value']:.3f} [{f_['lo']:.3f},{f_['hi']:.3f}] n={f_['n_exp']}") + " | " + ("-" if not s_ else f"{s_['value']:.3f} [{s_['lo']:.3f},{s_['hi']:.3f}] n={s_['n_exp']}") + " |")
if epsum:
    L += ["", "## Epoch selection (published models): best epoch by validation RMSE per fit; a best epoch of 1-2 would signal the earlier early-checkpoint problem", "| arm | rung | fits | median best epoch | min-max | epochs run | share best<=2 | best at last epoch |", "|---|---|---|---|---|---|---|---|"]
    for x in epsum: L.append(f"| {AL.get(x['arm'], x['arm'])} | {XL.get(x['rung'], x['rung'])} | {x['n_fits']} | {x['median_best_epoch']:.0f} | {x['min_best_epoch']}-{x['max_best_epoch']} | {x['n_epochs_min']}-{x['n_epochs_max']} | {x['share_best_epoch_le2']:.2f} | {x['n_best_at_last_epoch']} |")
L += (["", "## Collapsed fits (constant scores on the first fit; refit once with another seed)"] + [f"- {x['arm']} {x['rung']} fold {x['fold']}: {x['event']}" for x in coll]) if coll else []
L += ["", "## Limits and deviations", "- 1 partition seed and 1 model seed; intervals cover lab sampling only; unadjusted for multiplicity.",
      "- cap10 is the expected capture under random tie-breaking at the cut (XGBoost scores tie for identical inputs); results/ladder7_matched.csv uses the per-hit indicator 'average-rank percentile > 0.9' for `cap`, so the two differ slightly wherever scores tie.",
      "- Published recipes are retrained from scratch (no shipped checkpoints); LiON arm = the source settings (40 epochs) once the exact run is complete, but the preliminary snapshot used 20 epochs and FFN hidden 600; LiON receives only the 16 formulation/dose and grouped-context columns beside its molecular graph and chemprop `morgan_count` fingerprints (radius 2, 2048 bits; no further hand-crafted structure descriptors); AGILE receives the same 16 columns plus the 813 Mordred descriptors of its own fine-tuning file (the exact transform of three `log_` columns is not stated in its source); the XGBoost arms receive count Morgan bits and structure descriptors.",
      "- lam's settings (B=6000 etc.) were chosen on the Nov-16 test splits, which favours lam; the published models' validation-based epoch selection is the recipes' own rule.",
      "- Lab and experiment rungs have uneven folds (the largest lab is 41% of rows, the largest experiment and publication 22%); see `ladder7_fold_fractions.csv` (in `inputs/`).",
      "- Capture has a ceiling below 1 for tie-heavy experiments (a hit set enlarged by ties at the top-10% cut); model-seed noise is not measured (one seed per arm).",
      "- A collapsed fit (constant scores on the first try) is refit once with another initialisation seed (`ladder7_collapsed.csv`); if it stays constant its experiments drop out of the macro means (n_exp shows it).",
      "- Partial runs compare arms on common folds only; chemistry-rung experiments are then scored on a subset of their rows.", "",
      "## Files", "`ladder7_results.csv` (arm x rung x metric, all experiments), `ladder7_stratified.csv`, `ladder7_per_experiment.csv`, `ladder7_paired.csv` (level differences, drops, drop differences), `ladder7_controls.csv`, `ladder7_epochlog.csv`, `ladder7_epoch_summary.csv`, `ladder7_status.csv`, `ladder7_collapsed.csv`, `ladder7_fold_fractions.csv` (in `inputs/`)." ]
open(os.path.join(RES, f"LADDER7_REPORT{SUF}.md"), "w").write("\n".join(L) + "\n")
print(STAT); print("rungs with data:", list(MASK)); print("wrote results/LADDER7_REPORT%s.md and ladder7_*%s.csv" % (SUF, SUF))
