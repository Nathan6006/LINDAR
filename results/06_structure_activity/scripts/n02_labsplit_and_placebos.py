"""Stream N: (a) lab-split validation of the whole scorecard (500 splits, seed 20261124), (b) placebo null calibration (200 per type).
Outputs: outputs/cache/n02_labsplit_summary.csv, n02_labsplit_rule.csv, n02_placebo_calibration.csv"""
import sys, os, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import n_core as C, p3lib
RES = p3lib.OUT
S = pd.read_csv(os.path.join(RES, "n01_summary.csv"))
LT = pd.read_csv(os.path.join(RES, "n01_labtables.csv.gz"))
CTRL = {"C1", "P1", "P2", "P3"}
NSPL = 500
rng = np.random.default_rng(20261124)

# ---------------------------------------------------------------- (a) lab splits
prim = S[S.primary & (S.cohort == "all") & ~S.adj.str.startswith("A2")].copy()
pred_sign = prim.drop_duplicates("rule").set_index("rule").s.to_dict()
out_rows, rule_rows = [], []
t0 = time.time()
for arm in ("vitro", "vivo"):
    for adj in ("raw", "A1"):
        sub = LT[(LT.arm == arm) & (LT.cohort == "all") & (LT.adj == adj)]
        # primary scale only: rho for mol rules, beta for form/N40
        keep = []
        for rid, g in sub.groupby("rule"):
            sc = prim[(prim.rule == rid) & (prim.arm == arm) & (prim.adj == adj)].scale
            if len(sc) == 0: continue
            keep.append(g[g.scale == sc.iloc[0]])
        sub = pd.concat(keep) if keep else sub.iloc[:0]
        sub = sub[sub.rule != "N41"]
        labs = sorted(sub.lab.unique())
        rules = sorted(sub.rule.unique())
        tab = {r: g.set_index("lab")[["z", "v"]] for r, g in sub.groupby("rule")}
        nl = len(labs)
        hits = {r: [0, 0, 0] for r in rules}   # discovery hits, sign kept, replicated
        per = []
        for sp in range(NSPL):
            perm = rng.permutation(labs); A = set(perm[: nl // 2]); B = set(perm[nl // 2:])
            n_h = n_k = n_r = n_hp = n_kp = n_rp = n_ho = n_ko = n_ro = 0
            for r in rules:
                tb = tab[r]
                a = tb[tb.index.isin(A)]; b = tb[tb.index.isin(B)]
                if len(a) < 3 or len(b) < 3: continue
                ha = C.re_hk(a.z.values, a.v.values)
                if not (ha["p"] < 0.05): continue
                hb = C.re_hk(b.z.values, b.v.values)
                kept = np.sign(hb["mu"]) == np.sign(ha["mu"]); rep = kept and hb["p"] < 0.05
                pred = np.sign(ha["mu"]) == pred_sign.get(r, 1)
                hits[r][0] += 1; hits[r][1] += kept; hits[r][2] += rep
                if r in CTRL: continue
                n_h += 1; n_k += kept; n_r += rep
                if pred: n_hp += 1; n_kp += kept; n_rp += rep
                else: n_ho += 1; n_ko += kept; n_ro += rep
            per.append((n_h, n_k, n_r, n_hp, n_kp, n_rp, n_ho, n_ko, n_ro))
        P = np.array(per, float)
        out_rows.append(dict(arm=arm, adj=adj, n_labs=nl, n_rules=len([r for r in rules if r not in CTRL]), splits=NSPL,
                             mean_hits_per_split=P[:, 0].mean(), frac_hits_sign_kept=P[:, 1].sum() / max(P[:, 0].sum(), 1),
                             frac_hits_replicated_p05=P[:, 2].sum() / max(P[:, 0].sum(), 1),
                             pred_hits=P[:, 3].sum(), pred_sign_kept=P[:, 4].sum() / max(P[:, 3].sum(), 1), pred_replicated=P[:, 5].sum() / max(P[:, 3].sum(), 1),
                             opp_hits=P[:, 6].sum(), opp_sign_kept=P[:, 7].sum() / max(P[:, 6].sum(), 1), opp_replicated=P[:, 8].sum() / max(P[:, 6].sum(), 1)))
        for r in rules:
            h = hits[r]
            rule_rows.append(dict(arm=arm, adj=adj, rule=r, splits_with_hit=h[0], sign_kept_frac=h[1] / h[0] if h[0] else np.nan,
                                  replicated_frac=h[2] / h[0] if h[0] else np.nan, hit_rate=h[0] / NSPL))
        print(arm, adj, "done", round(time.time() - t0), flush=True)
pd.DataFrame(out_rows).to_csv(os.path.join(RES, "n02_labsplit_summary.csv"), index=False)
pd.DataFrame(rule_rows).to_csv(os.path.join(RES, "n02_labsplit_rule.csv"), index=False)

# ---------------------------------------------------------------- (b) placebo calibration
def hv(salt, s):
    return int(hashlib.md5((salt + s).encode()).hexdigest()[:8], 16)
cal = []
NP = 200
for arm in ("vitro", "vivo"):
    t = C.lipid_tab(arm, "all")
    u, inv = np.unique(t.IL_SMILES.values, return_inverse=True)
    fam = t.il_name.astype(str).str.split("_").str[0].values
    uf, finv = np.unique(fam, return_inverse=True)
    groups = [np.where(t.eblock.values == b)[0] for b in pd.unique(t.eblock.values)]
    y = t.value.values.astype(float); lab = t.lab.values
    for typ in ("P1", "P2", "P3"):
        res = []
        for i in range(NP):
            salt = f"N_cal_{typ}_{i}_"
            if typ == "P1": x_all = np.array([float(hv(salt, s) & 1) for s in u])[inv]; binary = True
            elif typ == "P2": x_all = np.array([hv(salt, s) / 0xFFFFFFFF for s in u])[inv]; binary = False
            else: x_all = np.array([float(hv(salt, s) & 1) for s in uf])[finv]; binary = True
            rows = []
            for ix in groups:
                m = C.mol_block(x_all[ix], y[ix], [], binary)
                if m: rows.append(dict(block=str(ix[0]), lab=lab[ix[0]], **m))
            L = C.lab_table(pd.DataFrame(rows), "rho") if rows else pd.DataFrame(columns=["lab", "z", "v", "nb"])
            r = C.summarize(L, +1, "rho") if len(L) else dict(K=0)
            v1 = C.verdict(r, +1, 0.0) if r.get("K", 0) >= 3 else "UNTESTABLE"
            res.append(dict(K=r.get("K", 0), p=r.get("p", np.nan), v=v1, mu=r.get("mu", np.nan)))
        R = pd.DataFrame(res); ok = R[R.K >= 3]
        cal.append(dict(arm=arm, type=typ, n=len(R), n_testable=len(ok), frac_p_lt_05=float((ok.p < 0.05).mean()),
                        frac_SUPPORTED_noq=float((ok.v == "SUPPORTED").mean()), frac_OPPOSITE_noq=float((ok.v == "OPPOSITE").mean()),
                        frac_WEAK=float((ok.v == "WEAK").mean()), frac_WEAK_OPP=float((ok.v == "WEAK_OPPOSITE").mean()),
                        sd_mu=float(ok.mu.std())))
        print(arm, typ, cal[-1], flush=True)
pd.DataFrame(cal).to_csv(os.path.join(RES, "n02_placebo_calibration.csv"), index=False)
