"""G01: necessary-condition / forbidden-zone rule scan.
Rule = (feature f, threshold t), condition C: f >= t.  Outcomes (within block, fractional tie-aware membership):
  top10, top25 (top 10%/25% of lipids by block value), dead25 (bottom 25%).
Per block (>=30 lipids): 2x2 weighted table (C x outcome) -> Haldane log OR; and zone RRs:
  RR_low = P(outcome | f<t)/q, RR_high = P(outcome | f>=t)/q (one-pseudo-observation shrinkage to q).
Blocks -> lab (inverse-variance mean; lab variance = harmonic mean of block variances = conservative: blocks of a lab share lipids)
-> DerSimonian-Laird across labs.  Variants: all, nocav, clean, chem, nodisc (blocks with >=10 distinct values), size-stratified (all).
Lab-split discovery/validation (200 splits), LOLO, and within-block permutation null.
usage: python3 -I g01_rules.py [nperm]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import *
from scipy.stats import rankdata

QS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
OUTC = [("top10", 0.10, "top"), ("top25", 0.25, "top"), ("dead25", 0.25, "bottom")]
SIZE_PROXY_RHO = 0.9


def build_rules(arm):
    lt = lipid_blocks(arm, "all")
    u = lt.drop_duplicates("IL_SMILES")
    rules = []
    for f in FEATS:
        x = u[f].astype(float).values; x = x[np.isfinite(x)]
        if len(np.unique(x)) < 2: continue
        if len(np.unique(x)) == 2: ts = [float(np.unique(x)[1])]
        else:
            ts = np.unique(np.quantile(x, QS, method="higher"))
            ts = np.unique(np.round(ts, 2)) if x.dtype.kind == "f" and not np.allclose(x, np.round(x)) else np.unique(ts)
        for t in ts:
            frac = (x >= t).mean()
            if 0.03 <= frac <= 0.97: rules.append((f, float(t), float(frac)))
    return pd.DataFrame(rules, columns=["feature", "t", "frac_pool"])


class Prep:
    def __init__(self, lt, rules):
        self.rules = rules
        fidx = {f: i for i, f in enumerate(FEATS)}
        self.ridx = np.array([fidx[f] for f in rules.feature]); self.t = rules.t.values
        self.blocks = []
        for bk, g in lt.groupby("block", sort=True):
            X = g[FEATS].astype(float).values
            Mf = np.isfinite(X)
            Cm = ((X[:, self.ridx] >= self.t[None, :]) & Mf[:, self.ridx]).astype(np.float32)
            Mr = Mf[:, self.ridx].astype(np.float32)
            v = g.value.values
            W = np.zeros((len(g), 3)); bf = np.zeros(3)
            for j, (_, q, side) in enumerate(OUTC):
                W[:, j], bf[j] = quota_weights(v, q, side)
            ha = g["Heavy.Atoms"].values.astype(float)
            r = rankdata(ha, method="average") / (len(ha) + 1)
            st = np.minimum((r * 3).astype(int), 2)
            B = dict(block=bk, lab=g.lab.iloc[0], exp=g.exp.iloc[0], n=len(g), nu=len(np.unique(v)), Cm=Cm, Mr=Mr, W=W, bf=bf,
                     q=np.array([o[1] for o in OUTC]), strata=st, N=Mr.sum(0), nC=Cm.sum(0))
            B["usable"] = bf <= 0.5
            self.blocks.append(B)

    def _tab(self, B, ix, W, q, minside=5):
        Cm = B["Cm"][ix]; Mr = B["Mr"][ix]; w = W[ix]
        N = Mr.sum(0); nC = Cm.sum(0)
        a = Cm.T @ w                       # R x 3  weighted top in C
        nT = Mr.T @ w                      # R x 3
        nCc = nC[:, None]; Nn = N[:, None]
        b = nCc - a; c = nT - a; d = Nn - nT - nCc + a
        lor = np.log((a + .5) * (d + .5) / ((b + .5) * (c + .5)))
        var = 1 / (a + .5) + 1 / (b + .5) + 1 / (c + .5) + 1 / (d + .5)
        ok = (nCc >= minside) & ((Nn - nCc) >= minside) & (nT >= 1.0) & ((Nn - nT) >= 1.0)
        qq = q[None, :]
        nlow = Nn - nCc
        pl = (c + qq) / (nlow + 1); ph = (a + qq) / (nCc + 1)
        rrl = np.log(pl / qq); vrl = (1 - pl) / ((nlow + 1) * pl)
        rrh = np.log(ph / qq); vrh = (1 - ph) / ((nCc + 1) * ph)
        return dict(lor=(lor, var, ok), rrl=(rrl, vrl, ok), rrh=(rrh, vrh, ok), c=c, nT=nT, nlow=nlow)


def lab_arrays(P, W_over=None, strat=False, nodisc=False):
    """Full pass returning lab-level Z,V for lor/rrl/rrh and raw descriptive v_top (fraction of top lipids in low zone)."""
    R = len(P.rules); labs = sorted(set(b["lab"] for b in P.blocks)); li = {l: i for i, l in enumerate(labs)}; L = len(labs)
    keys = ["lor", "rrl", "rrh"] if not strat else ["lor"]
    S1 = {k: np.zeros((L, R, 3)) for k in keys}; SW = {k: np.zeros((L, R, 3)) for k in keys}; NB = {k: np.zeros((L, R, 3)) for k in keys}
    raw_top_low = np.zeros((L, R, 3)); raw_w = np.zeros((L, R, 3)); raw_base_low = np.zeros((L, R, 3))
    for bi, B in enumerate(P.blocks):
        if nodisc and B["nu"] < 10: continue
        W = B["W"] if W_over is None else W_over[bi]
        q = B["q"]; l = li[B["lab"]]
        if not strat:
            r = P._tab(B, np.arange(B["n"]), W, q)
        else:
            R_ = len(P.rules); accw = np.zeros((R_, 3)); acc = np.zeros((R_, 3)); ok = np.zeros((R_, 3))
            for s in range(3):
                ix = np.where(B["strata"] == s)[0]
                if len(ix) < 6: continue
                r_ = P._tab(B, ix, W, q, minside=2)
                y, v, m = r_["lor"]; w = np.where(m, 1 / np.where(m, v, 1), 0.0)
                accw += w; acc += w * np.where(m, y, 0); ok += m
            with np.errstate(all="ignore"):
                y = acc / accw; v = 1 / accw
            r = dict(lor=(y, v, (ok >= 2) & (accw > 0)))
        for k in keys:
            y, v, m = r[k]; m = m & B["usable"][None, :]
            iv = np.where(m, 1 / np.where(m, v, 1), 0.0)
            S1[k][l] += iv * np.where(m, y, 0); SW[k][l] += iv; NB[k][l] += m
        if not strat:
            y, v, m = r["lor"]; m = m & B["usable"][None, :]
            nT = r["nT"]; wt = np.where(m, nT, 0.0)
            raw_top_low += wt * np.where(m, r["c"] / np.where(nT > 0, nT, 1), 0); raw_w += wt
            raw_base_low += wt * np.where(m, r["nlow"] / B["N"][:, None], 0)
    Z = {}; V = {}
    for k in keys:
        with np.errstate(all="ignore"):
            z = S1[k] / SW[k]
            # lab variance = 1/mean(1/v) = nblocks/sum(1/v)... harmonic mean of block variances
            v = NB[k] / SW[k]
        z[SW[k] == 0] = np.nan; v[SW[k] == 0] = np.nan
        Z[k] = z; V[k] = v
    extra = {}
    if not strat:
        with np.errstate(all="ignore"):
            extra = dict(top_low=raw_top_low / raw_w, base_low=raw_base_low / raw_w, lab_w=raw_w)
    return labs, Z, V, extra


def meta_all(Z, V, minlabs=3):
    """RE per rule/outcome over labs. Z,V [L,R,3] -> dict of [R,3]"""
    outs = [re_vec(Z[:, :, j], V[:, :, j], minlabs) for j in range(3)]
    return {k: np.stack([o[k] for o in outs], axis=1) for k in outs[0]}


def lolo(Z, V):
    L = Z.shape[0]; mus = []; ps = []
    for i in range(L):
        keep = np.ones(L, bool); keep[i] = False
        m = meta_all(Z[keep], V[keep]); mus.append(m["mu"]); ps.append(m["p"])
    mus = np.array(mus); ps = np.array(ps)
    return np.nanmin(mus, 0), np.nanmax(mus, 0), np.nanmax(ps, 0)


def split_validation(Z, V, nsplit=200, seed=0, minlabs=3, effect_min=np.log(1.5), RR=None):
    """lab-split discovery/validation. returns per-rule arrays [R,3]: n_hit, n_val, mean heldout signed logOR, + overall per outcome"""
    rng = np.random.default_rng(seed); L = Z.shape[0]; R = Z.shape[1]
    hit = np.zeros((R, 3)); val = np.zeros((R, 3)); ho = np.zeros((R, 3)); ho_n = np.zeros((R, 3))
    hz = np.zeros((R, 3)); hz_n = np.zeros((R, 3)); hz_conf = np.zeros((R, 3))
    nhits = np.zeros((nsplit, 3)); nvals = np.zeros((nsplit, 3)); signok = np.zeros((nsplit, 3))
    for s in range(nsplit):
        perm = rng.permutation(L); D = perm[: L // 2]; H = perm[L // 2:]
        md = meta_all(Z[D], V[D], minlabs); mh = meta_all(Z[H], V[H], minlabs)
        if RR is not None:
            hl = meta_all(RR[0][H], RR[1][H], minlabs); hh = meta_all(RR[2][H], RR[3][H], minlabs)
        for j in range(3):
            q = bh(md["p"][:, j])
            h = np.isfinite(q) & (q < 0.05) & (np.abs(md["mu"][:, j]) >= effect_min)
            sg = np.sign(md["mu"][:, j])
            v_ = h & (np.sign(mh["mu"][:, j]) == sg) & (mh["p"][:, j] < 0.05)
            hit[:, j] += h; val[:, j] += v_
            m = h & np.isfinite(mh["mu"][:, j]); ho[m, j] += (sg * mh["mu"][:, j])[m]; ho_n[m, j] += 1
            if RR is not None:
                # depleted zone chosen in discovery: logOR>0 (high zone enriched) => low zone depleted -> held-out low-zone logRR; else high zone
                zl = np.where(sg > 0, hl["mu"][:, j], hh["mu"][:, j]); zp = np.where(sg > 0, hl["p"][:, j], hh["p"][:, j])
                mm = h & np.isfinite(zl); hz[mm, j] += zl[mm]; hz_n[mm, j] += 1; hz_conf[mm, j] += ((zl < 0) & (zp < 0.05))[mm]
            nhits[s, j] = h.sum(); nvals[s, j] = v_.sum(); signok[s, j] = (h & (np.sign(mh["mu"][:, j]) == sg)).sum()
    return dict(hit=hit, val=val, ho=np.where(ho_n > 0, ho / np.maximum(ho_n, 1), np.nan), hz=np.where(hz_n > 0, hz / np.maximum(hz_n, 1), np.nan), hz_conf=hz_conf, hz_n=hz_n, nhits=nhits, nvals=nvals, signok=signok)


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    t0 = time.time(); summary = {}
    for arm in ("vitro", "vivo"):
        rules = build_rules(arm); R = len(rules)
        print(arm, "rules", R, flush=True)
        base = rules.copy()
        variants = {}
        Ps = {}
        for mode in ("all", "nocav", "clean", "chem"):
            lt = lipid_blocks(arm, mode); Ps[mode] = Prep(lt, rules)
            print(arm, mode, "blocks", len(Ps[mode].blocks), "labs", len(set(b["lab"] for b in Ps[mode].blocks)), round(time.time() - t0), flush=True)
        P = Ps["all"]
        bt = pd.DataFrame([dict(arm=arm, block=b["block"], lab=b["lab"], exp=b["exp"], n=b["n"], nu=b["nu"], bf_top10=b["bf"][0], bf_top25=b["bf"][1], bf_dead25=b["bf"][2],
                                usable_top10=b["usable"][0], usable_top25=b["usable"][1], usable_dead25=b["usable"][2]) for b in P.blocks])
        bt.to_csv(os.path.join(RES, f"g01_blocks_{arm}.csv"), index=False)
        # variants
        res = {}
        labs, Z, V, ex = lab_arrays(P); res["all"] = (labs, Z, V, ex)
        for mode in ("nocav", "clean", "chem"):
            res[mode] = lab_arrays(Ps[mode])
        res["nodisc"] = lab_arrays(P, nodisc=True)
        res["strat"] = lab_arrays(P, strat=True)
        print(arm, "variants done", round(time.time() - t0), flush=True)
        rows = []
        M = {k: meta_all(v[1]["lor"], v[2]["lor"]) for k, v in res.items()}
        MR = {k: (meta_all(res[k][1]["rrl"], res[k][2]["rrl"]), meta_all(res[k][1]["rrh"], res[k][2]["rrh"])) for k in ("all", "nocav", "clean", "chem", "nodisc")}
        lo_min, lo_max, lo_pmax = lolo(Z["lor"], V["lor"])
        # size-proxy flag
        u = lipid_blocks(arm, "all").drop_duplicates("IL_SMILES")
        pr = {f: abs(stats.spearmanr(u[f].astype(float), u["Heavy.Atoms"].astype(float), nan_policy="omit")[0]) for f in FEATS}
        sv = split_validation(Z["lor"], V["lor"], 200, seed=1, RR=(Z["rrl"], V["rrl"], Z["rrh"], V["rrh"]))
        print(arm, "split-val done", round(time.time() - t0), flush=True)
        ma = M["all"]
        for j, (oc, q, side) in enumerate(OUTC):
            qv = bh(ma["p"][:, j])
            for r in range(R):
                d = dict(arm=arm, outcome=oc, feature=rules.feature[r], t=rules.t[r], frac_pool=rules.frac_pool[r])
                for k in ("all", "nocav", "clean", "chem", "nodisc", "strat"):
                    m = M[k]
                    d[f"lor_{k}"] = m["mu"][r, j]; d[f"se_{k}"] = m["se"][r, j]; d[f"p_{k}"] = m["p"][r, j]; d[f"k_{k}"] = m["k"][r, j]
                    d[f"pos_{k}"] = m["pos"][r, j]; d[f"neg_{k}"] = m["neg"][r, j]
                d["I2"] = ma["I2"][r, j]; d["q_all"] = qv[r]
                d["lolo_min"] = lo_min[r, j]; d["lolo_max"] = lo_max[r, j]; d["lolo_pmax"] = lo_pmax[r, j]
                for k in ("all", "nocav", "clean", "chem", "nodisc"):
                    ml, mh = MR[k]
                    d[f"rrlow_{k}"] = np.exp(ml["mu"][r, j]); d[f"rrlow_p_{k}"] = ml["p"][r, j]
                    d[f"rrhigh_{k}"] = np.exp(mh["mu"][r, j]); d[f"rrhigh_p_{k}"] = mh["p"][r, j]
                d["rrlow_pos_all"] = MR["all"][0]["pos"][r, j]; d["rrlow_neg_all"] = MR["all"][0]["neg"][r, j]
                d["rrhigh_pos_all"] = MR["all"][1]["pos"][r, j]; d["rrhigh_neg_all"] = MR["all"][1]["neg"][r, j]
                d["top_in_low_zone"] = np.nanmean(ex["top_low"][:, r, j]); d["base_low_zone"] = np.nanmean(ex["base_low"][:, r, j])
                d["split_hit"] = sv["hit"][r, j] / 200; d["split_val"] = sv["val"][r, j]; d["split_val_given_hit"] = sv["val"][r, j] / sv["hit"][r, j] if sv["hit"][r, j] else np.nan
                d["split_heldout_logOR"] = sv["ho"][r, j]; d["split_heldout_zone_logRR"] = sv["hz"][r, j]; d["split_zone_confirm_frac"] = sv["hz_conf"][r, j] / sv["hz_n"][r, j] if sv["hz_n"][r, j] else np.nan
                d["size_proxy"] = pr[rules.feature[r]] > SIZE_PROXY_RHO
                rows.append(d)
        pd.DataFrame(rows).to_csv(os.path.join(RES, f"g01_rules_{arm}.csv"), index=False)
        summary[arm] = dict(rules=R, n_labs=len(labs), n_blocks=len(P.blocks), nhits_mean=sv["nhits"].mean(0).tolist(), nvals_mean=sv["nvals"].mean(0).tolist(),
                            signok_mean=sv["signok"].mean(0).tolist())
        # permutation null (within-block shuffle of value => shuffle W rows), full-sample + 20 splits each
        rng = np.random.default_rng(123); nulls = []
        for pi in range(nperm):
            Wp = [B["W"][rng.permutation(B["n"])] for B in P.blocks]
            lb, Zp, Vp, _ = lab_arrays(P, W_over=Wp)
            mp = meta_all(Zp["lor"], Vp["lor"])
            svp = split_validation(Zp["lor"], Vp["lor"], 20, seed=pi)
            for j, (oc, _, _) in enumerate(OUTC):
                qv = bh(mp["p"][:, j])
                nulls.append(dict(arm=arm, outcome=oc, perm=pi, n_rules=int(np.isfinite(mp["p"][:, j]).sum()), p05=int((mp["p"][:, j] < 0.05).sum()),
                                  q05=int((qv < 0.05).sum()), q05_eff=int(((qv < 0.05) & (np.abs(mp["mu"][:, j]) >= np.log(1.5))).sum()),
                                  split_hits=float(svp["nhits"][:, j].mean()), split_vals=float(svp["nvals"][:, j].mean())))
            if pi % 5 == 0: print(arm, "perm", pi, round(time.time() - t0), flush=True)
        pd.DataFrame(nulls).to_csv(os.path.join(RES, f"g01_null_{arm}.csv"), index=False)
    json.dump(summary, open(os.path.join(RES, "g01_summary.json"), "w"), indent=1)
    print("done", round(time.time() - t0))

if __name__ == "__main__":
    main()
