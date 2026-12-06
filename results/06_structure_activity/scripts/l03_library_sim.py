"""L03: rule-guided library-design simulation.  Each corpus block (>=15 lipids; stream F's table) is a virtual screen of the HELD-OUT lab:
the pool = the lipids that lab actually measured in that block; a policy picks N of them WITHOUT looking at the held-out lab's values.
Everything learned (filter thresholds, model) uses OTHER labs only (and drops training rows whose IL_SMILES also occur in the held-out lab's pool).

POLICIES
 random            N lipids uniformly from the pool
 filter_greedy     conjunction of <=4 rules learned on other labs (G05-style greedy: maximise lab-mean top-10% enrichment subject to lab-mean recall >=0.90,
                   stop at <2% EF gain); library = random N among passers (fill with random non-passers if passers < N)
 filter_template   G/F soft-constraint TEMPLATE with thresholds learned on other labs: hydrophobic_C_nohet>=t1 (largest t with train recall>=0.95),
                   LogP window [lo,hi] (recall>=0.95 each side), n_basic_N>=1, avoid n_hydroxyl>0 / n_ether>0 / tail_min_len<=6 (each kept only if train EF>1);
                   passers sampled with weight w (= clipped train lift of n_N_with_methyl>=1) for the N-methyl preference.  NOTE: the CHOICE of template features
                   comes from rounds 1-2 (all labs) -> mild selection leakage; filter_greedy has no such leak.
 diverse           greedy MaxMin on count ECFP4 (r2, 2048, counts clipped at 8) Tanimoto over the whole pool, random start
 filter_fixedG     the example constants quoted in the task (hydrophobic_C_nohet>=25, LogP 9.5-14, n_basic_N>=1, no hydroxyl, no ether, tail_min_len>=7) -- NOT learned
                   on other labs (they come from rounds 1-2 on all labs): shown only to price what those exact cut-offs cost
 filter_diverse    MaxMin among filter_greedy passers
 model_top         top N by honest LOLO chemrec_rf score (stream F model; trained on other labs)
 model_diverse     MaxMin picking N out of the top 4N by the same score
 oracle            top N by the pool's own measured value (upper bound on hit rate; not a policy)
TRUTH
 A (as measured)   truth = block value y of the lipid mean (noise inside truth: optimistic)
 B (noise-aware)   truth = latent T drawn from the Wiener posterior given y (shrink factor V_T/(V_T+sigma2/n_i), sigma2 from l02), new screen reading = T + eps (eps ~ N(0, sigma2)):
                   'winner' = lipid with the highest NEW reading in the library, quality = its latent percentile.
METRICS per block x N x policy (R=100 reps; means): best_pct, p_top10 (library contains a lipid in the pool's top 10%), hit10 (fraction of library in top 10%), p_top1,
 n_top1 (expected # of top-1% lipids), winner_pct (A: y-percentile of argmax(y+eps); B: latent percentile of argmax(T+eps)).  Also pool-level: keep fraction and recall of top10/top1 by the filter.
usage: python3 -I l03_library_sim.py ARM   -> outputs/cache/l03_sim_{arm}.csv.gz, l03_filters_{arm}.csv
"""
import sys, os, json, time, zlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import f_common as F, p3lib
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
arm = sys.argv[1]
RES = p3lib.OUT
NS = [24, 48, 96, 192, 384]
R = 100
RULE_FEATS = ["hydrophobic_C_nohet", "LogP", "Rotatable.Bonds", "Heavy.Atoms", "tail_total_C", "tail_min_len", "n_tails", "n_basic_N", "n_N_with_methyl",
              "n_hydroxyl", "n_ether", "o_to_n", "Molar.Refractivity", "n_tail_arms6", "Topological.Polar.Surface.Area", "n_ester"]

t = F.build(arm, "all")
pr = pd.read_csv(os.path.join(RES, f"l01_lolo_preds_{arm}_all.csv.gz"))[["block", "IL_SMILES", "pred_chemrec_rf"]]
t = t.merge(pr, on=["block", "IL_SMILES"], how="left")
Bq = pd.read_csv(os.path.join(RES, f"l02_block_budget_{arm}.csv")).set_index("block")
def tie_w(y, K):
    """tie-aware quota membership: exactly K expected members; the tie group straddling the cut shares the remaining quota. returns (w, size of boundary tie group)"""
    c = np.sort(y)[::-1][K - 1]
    above = y > c; tie = y == c
    w = above.astype(float) + tie * (K - above.sum()) / tie.sum()
    return w, int(tie.sum())


# top sets: quota K10=ceil(0.10 n), K1=max(1,ceil(0.01 n)); ties at the cut share the quota (fractional membership).  Blocks whose boundary tie group is >50% of the
# block are EXCLUDED from top-10% metrics and from rule learning (their top-10% is not resolvable; G's rule).
t["top10"] = 0.0; t["top1"] = 0.0; t["excl10"] = False
for bk, ix in t.groupby("block").indices.items():
    y = t.value.values[ix]; n = len(y)
    w10, tg = tie_w(y, int(np.ceil(0.10 * n))); w1, _ = tie_w(y, max(1, int(np.ceil(0.01 * n))))
    t.iloc[ix, t.columns.get_loc("top10")] = w10; t.iloc[ix, t.columns.get_loc("top1")] = w1
    t.iloc[ix, t.columns.get_loc("excl10")] = tg > 0.5 * n
EXCL = set(t[t.excl10].block.unique())
print("blocks excluded (boundary tie group >50% of block):", sorted(EXCL), flush=True)

# ---- fingerprints (count ECFP4)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
uniq = t.IL_SMILES.unique()
FP = {}
for s in uniq:
    m = Chem.MolFromSmiles(s)
    FP[s] = np.minimum(gen.GetCountFingerprintAsNumPy(m), 8).astype(np.uint8)


def sim_matrix(smiles):
    A = np.stack([FP[s] for s in smiles]).astype(np.float32)
    S = A.sum(1)
    mn = np.zeros((len(smiles), len(smiles)), np.float32)
    for c in range(1, 9):
        Ac = (A >= c).astype(np.float32)
        if Ac.sum() == 0: break
        mn += Ac @ Ac.T
    return mn / (S[:, None] + S[None, :] - mn)


# ---- rule learning on training labs
def grid(vals):
    u = np.unique(vals)
    if len(u) <= 12: return u
    return np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19)))


def learn(train):
    """returns dict with greedy filter rules and template filter rules learned on `train` (other labs)."""
    blocks = [(g.lab.iloc[0], g) for _, g in train.groupby("block")]
    cand = []  # (feat, op, thr)
    for f in RULE_FEATS:
        for th in grid(train[f].values):
            cand.append((f, ">=", th)); cand.append((f, "<", th))
    # pass matrices per block
    PM = []
    for lab, g in blocks:
        M = np.stack([(g[f].values >= th) if op == ">=" else (g[f].values < th) for f, op, th in cand], 1)
        PM.append((lab, M, g.top10.values, g.top1.values))
    def labmean(vals_by_block, labs):
        d = {}
        for l, v in zip(labs, vals_by_block): d.setdefault(l, []).append(v)
        return np.mean([np.mean(v, 0) for v in d.values()], 0)
    labs = [p[0] for p in PM]
    # greedy
    keep = [np.ones(len(p[2]), bool) for p in PM]; chosen = []; ef_prev = 1.0
    for step in range(4):
        recs = []; kps = []
        for (lab, M, w, w1), k in zip(PM, keep):
            P = M & k[:, None]
            recs.append((w @ P) / max(w.sum(), 1)); kps.append(P.mean(0))
        rec = labmean(recs, labs); kp = labmean(kps, labs)
        with np.errstate(all="ignore"): ef = rec / kp
        ok = (rec >= 0.90) & (kp < 0.97) & (kp > 0.05) & np.isfinite(ef)
        if not ok.any(): break
        r = int(np.argmax(np.where(ok, ef, -1)))
        if ef[r] < ef_prev * 1.02: break
        chosen.append(cand[r]); ef_prev = ef[r]
        keep = [k & M[:, r] for (lab, M, w, w1), k in zip(PM, keep)]
    greedy = chosen
    # template
    def stat(rule_fn):
        recs = []; kps = []
        for lab, g in blocks:
            p = rule_fn(g); w = g.top10.values
            recs.append((lab, (w * p).sum() / max(w.sum(), 1), p.mean()))
        d = {}
        for l, r_, k_ in recs: d.setdefault(l, []).append((r_, k_))
        rec = np.mean([np.mean([a for a, b in v]) for v in d.values()]); kp = np.mean([np.mean([b for a, b in v]) for v in d.values()])
        return rec, kp
    tmpl = []
    f = "hydrophobic_C_nohet"; best = None
    for th in sorted(np.unique(np.quantile(train[f].values, np.linspace(0.01, 0.9, 90)))):
        rec, kp = stat(lambda g, th=th: g[f].values >= th)
        if rec >= 0.95: best = th
    if best is not None: tmpl.append((f, ">=", best))
    f = "LogP"; lo = None; hi = None
    for th in sorted(np.unique(np.quantile(train[f].values, np.linspace(0.01, 0.9, 90)))):
        rec, kp = stat(lambda g, th=th: g[f].values >= th)
        if rec >= 0.95: lo = th
    for th in sorted(np.unique(np.quantile(train[f].values, np.linspace(0.1, 0.99, 90))))[::-1]:
        rec, kp = stat(lambda g, th=th: g[f].values <= th)
        if rec >= 0.95: hi = th
    if lo is not None: tmpl.append((f, ">=", lo))
    if hi is not None: tmpl.append((f, "<=", hi))
    tmpl.append(("n_basic_N", ">=", 1))
    base_rec, base_kp = 1.0, 1.0
    for f, op, th, fn in (("n_hydroxyl", "<", 1, lambda g: g.n_hydroxyl.values < 1), ("n_ether", "<", 1, lambda g: g.n_ether.values < 1),
                          ("tail_min_len", ">=", 7, lambda g: g.tail_min_len.values >= 7)):
        rec, kp = stat(fn)
        if rec / kp > 1.0: tmpl.append((f, op, th))
    # N-methyl preference weight
    a = train[train.n_N_with_methyl >= 1].top10.mean(); b = train[train.n_N_with_methyl < 1].top10.mean()
    wmeth = float(np.clip(a / b, 1.0, 3.0)) if b > 0 else 1.0
    return greedy, tmpl, wmeth


FIXEDG = [("hydrophobic_C_nohet", ">=", 25), ("LogP", ">=", 9.5), ("LogP", "<=", 14), ("n_basic_N", ">=", 1), ("n_hydroxyl", "<", 1), ("n_ether", "<", 1), ("tail_min_len", ">=", 7)]


def apply_rules(g, rules):
    p = np.ones(len(g), bool)
    for f, op, th in rules:
        v = g[f].values
        p &= (v >= th) if op == ">=" else ((v < th) if op == "<" else (v <= th))
    return p


def maxmin(S, cand_idx, n, start):
    """greedy MaxMin over cand_idx (indices into S): returns n picks. distance = 1 - Tanimoto."""
    cand_idx = np.asarray(cand_idx)
    n = min(n, len(cand_idx))
    sel = [start]; mind = 1 - S[start, cand_idx]; mind[cand_idx == start] = -1
    for _ in range(n - 1):
        j = int(np.argmax(mind)); i = cand_idx[j]; sel.append(i)
        mind = np.minimum(mind, 1 - S[i, cand_idx]); mind[j] = -1
    return np.array(sel)


def metrics(lib, y_top10, y_top1, pct, meas):
    if len(lib) == 0: return None
    j = lib[np.argmax(meas[lib])]
    return (pct[lib].max(), float(1 - np.prod(1 - y_top10[lib])), float(y_top10[lib].mean()), float(1 - np.prod(1 - y_top1[lib])), float(y_top1[lib].sum()), pct[j])


rows = []; frows = []
labs_all = sorted(t.lab.unique())
t0 = time.time()
for lab in labs_all:
    test = t[t.lab == lab]
    train = t[(t.lab != lab) & ~t.IL_SMILES.isin(set(test.IL_SMILES)) & ~t.excl10]
    greedy, tmpl, wmeth = learn(train)
    for bk, g in test.groupby("block", sort=False):
        if bk in EXCL: continue
        g = g.reset_index(drop=True); n = len(g)
        y = g.value.values
        top10 = g.top10.values; top1 = g.top1.values            # fractional (tie-aware) memberships
        pctA = (stats.rankdata(y) - 0.5) / n
        nrow = g.nrow.values.astype(float)
        s2 = Bq.loc[bk, "sigma2"]; V = Bq.loc[bk, "V"]
        se2 = s2 / nrow; VT = max(V - se2.mean(), 1e-3 * V); lam = VT / (VT + se2)
        mu = y.mean(); post_m = mu + lam * (y - mu); post_sd = np.sqrt(lam * se2)
        pg = apply_rules(g, greedy); pt = apply_rules(g, tmpl)
        pf = apply_rules(g, FIXEDG)
        S = sim_matrix(g.IL_SMILES.values)
        sc = g.pred_chemrec_rf.values
        order_model = np.argsort(-sc, kind="stable")
        order_oracle = np.argsort(-y, kind="stable")
        wts = np.where(g.n_N_with_methyl.values >= 1, wmeth, 1.0)
        nov = ~g.cl06.isin(set(train.cl06)).values        # novel = Butina-0.6 cluster with no lipid in any OTHER lab's pool
        def rec(m, w, sel): return (w * sel * m).sum() / (w * m).sum() if (w * m).sum() > 0 else np.nan
        frows.append(dict(arm=arm,
                          frac_pool_novel=float(nov.mean()), frac_top10_novel=float((top10 * nov).sum() / top10.sum()),
                          recall10_greedy_novel=rec(nov, top10, pg), recall10_greedy_known=rec(~nov, top10, pg),
                          recall10_tmpl_novel=rec(nov, top10, pt), recall10_tmpl_known=rec(~nov, top10, pt),
                          recall10_fixedG_novel=rec(nov, top10, pf), recall10_fixedG_known=rec(~nov, top10, pf), lab=lab, block=bk, n_pool=n, greedy_rules="; ".join(f"{f}{op}{th:.4g}" for f, op, th in greedy),
                          tmpl_rules="; ".join(f"{f}{op}{th:.4g}" for f, op, th in tmpl), wmeth=wmeth,
                          keep_greedy=pg.mean(), recall10_greedy=(top10 * pg).sum() / top10.sum(), recall1_greedy=(top1 * pg).sum() / max(top1.sum(), 1),
                          keep_tmpl=pt.mean(), recall10_tmpl=(top10 * pt).sum() / top10.sum(), recall1_tmpl=(top1 * pt).sum() / max(top1.sum(), 1),
                          keep_fixedG=pf.mean(), recall10_fixedG=(top10 * pf).sum() / top10.sum(), recall1_fixedG=(top1 * pf).sum() / max(top1.sum(), 1),
                          sigma2=s2, V=V, lam_mean=float(lam.mean())))
        for N in NS:
            if n < 2 * N: continue
            acc = {}
            def put(pol, scen, m):
                if m is None: return
                acc.setdefault((pol, scen), []).append(m)
            for r in range(R):
                rng = np.random.default_rng(zlib.crc32(f'{lab}|{bk}|{N}|{r}'.encode()))
                T = post_m + post_sd * rng.standard_normal(n)
                eps = np.sqrt(s2) * rng.standard_normal(n)
                pctT = (stats.rankdata(T) - 0.5) / n
                oT = np.argsort(-T); t10T = np.zeros(n); t10T[oT[:int(np.ceil(0.10 * n))]] = 1.0; t1T = np.zeros(n); t1T[oT[:max(1, int(np.ceil(0.01 * n)))]] = 1.0
                measA = y + eps; measB = T + eps
                libs = {}
                libs["random"] = rng.choice(n, N, replace=False)
                def filt_sample(mask, w=None):
                    idx = np.where(mask)[0]
                    if len(idx) >= N:
                        p = None if w is None else w[idx] / w[idx].sum()
                        return rng.choice(idx, N, replace=False, p=p)
                    rest = np.where(~mask)[0]
                    return np.concatenate([idx, rng.choice(rest, N - len(idx), replace=False)])
                libs["filter_greedy"] = filt_sample(pg)
                libs["filter_template"] = filt_sample(pt, wts)
                libs["filter_fixedG"] = filt_sample(pf)
                st = int(rng.integers(n))
                libs["diverse"] = maxmin(S, np.arange(n), N, st)
                idx = np.where(pg)[0]
                libs["filter_diverse"] = (maxmin(S, idx, N, int(rng.choice(idx))) if len(idx) >= N else libs["filter_greedy"])
                libs["model_top"] = order_model[:N]
                top4 = order_model[:4 * N]
                libs["model_diverse"] = maxmin(S, top4, N, int(rng.choice(top4)))
                libs["oracle"] = order_oracle[:N]
                for pol, lib in libs.items():
                    put(pol, "A", metrics(lib, top10, top1, pctA, y))        # noise-free: pick winner by true y
                    put(pol, "A_noisy", metrics(lib, top10, top1, pctA, measA))
                    put(pol, "B_latent", metrics(lib, t10T, t1T, pctT, T))
                    put(pol, "B_noisy", metrics(lib, t10T, t1T, pctT, measB))
            for (pol, scen), L in acc.items():
                m = np.mean(L, 0)
                rows.append(dict(arm=arm, lab=lab, block=bk, n_pool=n, N=N, policy=pol, scenario=scen, best_pct=m[0], p_top10=m[1], hit10=m[2], p_top1=m[3], n_top1=m[4], winner_pct=m[5]))
    print(lab, "done", round(time.time() - t0), "s; greedy:", greedy, "tmpl:", tmpl, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, f"l03_sim_{arm}.csv.gz"), index=False)
pd.DataFrame(frows).to_csv(os.path.join(RES, f"l03_filters_{arm}.csv"), index=False)
