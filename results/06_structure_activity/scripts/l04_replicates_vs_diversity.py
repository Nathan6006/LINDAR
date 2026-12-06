"""L04: replicates-vs-diversity allocation of a fixed measurement budget.
MODEL: candidate pool of M=2000 lipids with latent T_i ~ N(0,1) (unit = the true between-lipid SD of the block); one measurement of a lipid (a newly made formulation)
 = T_i + N(0, kappa), kappa = noise variance / true lipid variance (empirical: l04_kappa.csv from the l02 budget: kappa = f_noise/(1-f_noise) for single-row lipids).
 A chemistry prior can pre-select candidates: score = rho_m*T + sqrt(1-rho_m^2)*z (rho_m=0: none; 0.25 = stream F honest vitro model ~ rho 0.25).
BUDGET: B measurement units.  A distinct lipid costs (c + r) units for r replicate formulations (c = extra cost of obtaining a new lipid, in measurement units; c=0 means
 a new lipid is as cheap as one more replicate).  Pick the lipid with the highest mean measured value.
STRATEGIES: single-stage (n lipids x r replicates; n=floor(B/(c+r))), two-stage (n1 lipids x1 -> top k get r2 more replicates each; n1*(c+1)+k*r2 <= B; final pick = best mean among the k).
OUTCOME: E[T of the picked lipid] (SD units of the true lipid variance), P(picked lipid in true top 10% of the 2000-pool), E[latent percentile].
usage: python3 -I l04_replicates_vs_diversity.py -> outputs/cache/l04_kappa.csv, l04_single.csv, l04_two_stage.csv, l04_optimal.csv, l04_bench_table.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib
RES = p3lib.OUT
rng = np.random.default_rng(20261124)
M = 2000; REPS = 3000
Z = stats.norm.ppf((np.arange(M) + 0.5) / M)  # not used; pool drawn fresh each rep


def draw_pool(reps, rho_m):
    T = rng.standard_normal((reps, M))
    if rho_m == 0: order = None
    else:
        sc = rho_m * T + np.sqrt(1 - rho_m ** 2) * rng.standard_normal((reps, M))
        order = np.argsort(-sc, axis=1)
    return T, order


def pick_cands(T, order, n):
    if order is None: return T[:, :n]           # exchangeable: first n are a random sample
    return np.take_along_axis(T, order[:, :n], axis=1)


def summarize(sel_T, T):
    # percentile of selected within pool
    pct = (T < sel_T[:, None]).mean(1)
    return float(sel_T.mean()), float((pct >= 0.9).mean()), float(pct.mean())


def single(B, kappa, c, r, rho_m, T, order):
    n = int(B // (c + r))
    if n < 1: return None
    n = min(n, M)
    Tc = pick_cands(T, order, n)
    obs = Tc + np.sqrt(kappa / r) * rng.standard_normal(Tc.shape)
    j = obs.argmax(1); sel = Tc[np.arange(len(Tc)), j]
    return n, summarize(sel, T)


def two_stage(B, kappa, c, k, r2, rho_m, T, order):
    n1 = int((B - k * r2) // (c + 1))
    if n1 < k or n1 > M: return None
    Tc = pick_cands(T, order, n1)
    o1 = Tc + np.sqrt(kappa) * rng.standard_normal(Tc.shape)
    top = np.argsort(-o1, axis=1)[:, :k]
    Tk = np.take_along_axis(Tc, top, 1); o1k = np.take_along_axis(o1, top, 1)
    # r2 extra replicates; mean of (1+r2) readings
    o2 = Tk + np.sqrt(kappa / r2) * rng.standard_normal(Tk.shape)
    mean = (o1k + r2 * o2) / (1 + r2)
    j = mean.argmax(1); sel = Tk[np.arange(len(Tk)), j]
    return n1, summarize(sel, T)


# ---------- empirical kappa from the l02 budgets (single-row lipids approx: kappa = noise var / true var of lipid means)
kap = []
for arm in ("vitro", "vivo"):
    B = pd.read_csv(os.path.join(RES, f"l02_block_budget_{arm}.csv"))
    B["kappa_row"] = B.f_noise / (1 - B.f_noise).clip(lower=1e-3) * B.mean_rows_per_lipid   # f_noise is for lipid means; times rows per lipid -> single-measurement kappa
    B["arm"] = arm
    kap.append(B[["arm", "block", "lab", "f_noise", "mean_rows_per_lipid", "kappa_row", "sigma2_src", "f_noise_lo", "f_noise_hi"]])
K = pd.concat(kap); K.to_csv(os.path.join(RES, "l04_kappa.csv"), index=False)
KL = K.groupby("arm").apply(lambda x: x.groupby("lab").kappa_row.median().describe(percentiles=[.25, .5, .75]), include_groups=False)
print(KL)

BUDGETS = [48, 96, 192, 384, 768]
KAPPAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
COSTS = [0, 2, 5]
RHOS = [0.0, 0.25]
RS = [1, 2, 3, 4, 6, 8]
KS = [2, 3, 4, 6, 8, 12, 16, 24]
R2S = [2, 3, 4, 6, 8]
rowsS = []; rowsT = []
pools = {rho: draw_pool(REPS, rho) for rho in RHOS}
for rho in RHOS:
    T, order = pools[rho]
    for B in BUDGETS:
        for kappa in KAPPAS:
            for c in COSTS:
                for r in RS:
                    o = single(B, kappa, c, r, rho, T, order)
                    if o: rowsS.append(dict(B=B, kappa=kappa, c=c, rho_m=rho, r=r, n_lipids=o[0], E_T=o[1][0], p_top10=o[1][1], E_pct=o[1][2]))
                for k in KS:
                    for r2 in R2S:
                        o = two_stage(B, kappa, c, k, r2, rho, T, order)
                        if o: rowsT.append(dict(B=B, kappa=kappa, c=c, rho_m=rho, k=k, r2=r2, n1=o[0], E_T=o[1][0], p_top10=o[1][1], E_pct=o[1][2]))
S = pd.DataFrame(rowsS); Tt = pd.DataFrame(rowsT)
S.to_csv(os.path.join(RES, "l04_single.csv"), index=False); Tt.to_csv(os.path.join(RES, "l04_two_stage.csv"), index=False)
# optimal allocation: choose by E_T; MC error SE ~ 1/sqrt(3000) ~0.018 (SD of E_T over reps ~1) => report whether best beats r=1 by > 2 SE
opt = []
for (B, kappa, c, rho), g in S.groupby(["B", "kappa", "c", "rho_m"]):
    b1 = g[g.r == 1].iloc[0]; bs = g.loc[g.E_T.idxmax()]
    gt = Tt[(Tt.B == B) & (Tt.kappa == kappa) & (Tt.c == c) & (Tt.rho_m == rho)]
    bt = gt.loc[gt.E_T.idxmax()] if len(gt) else None
    opt.append(dict(B=B, kappa=kappa, c=c, rho_m=rho, E_T_all_distinct=b1.E_T, n_all_distinct=b1.n_lipids, p10_all_distinct=b1.p_top10,
                    best_single_r=int(bs.r), best_single_n=int(bs.n_lipids), E_T_best_single=bs.E_T, p10_best_single=bs.p_top10,
                    best2_k=None if bt is None else int(bt.k), best2_r2=None if bt is None else int(bt.r2), best2_n1=None if bt is None else int(bt.n1),
                    E_T_best_two_stage=None if bt is None else bt.E_T, p10_best_two_stage=None if bt is None else bt.p_top10))
O = pd.DataFrame(opt); O.to_csv(os.path.join(RES, "l04_optimal.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(O[O.rho_m == 0].round(3).to_string())
