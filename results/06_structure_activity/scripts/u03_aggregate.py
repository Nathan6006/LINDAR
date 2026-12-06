"""U03: aggregate block-level rows -> lab-level -> DL/HKSJ pooled estimates (rho and beta), LOLO, BH, and lab-split validation.
Reads outputs/cache/u02_blocks.csv.gz. Writes outputs/cache/u03_agg.csv (all estimates), outputs/cache/u03_lab_rho.csv.gz (lab-level z per feature, for splits),
outputs/cache/u03_labsplit.csv."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import u_common as U

def chunk(args):
    key, Bc = args
    rows = []; labrows = []
    arm, variant, defn = key
    for (adj, feat), g in Bc.groupby(["adj", "feature"], sort=False):
        full = (variant == "all")                      # LOLO / beta / like-for-like only for the primary variant
        kinds = [("rho", g)]
        gt = None
        if defn != "pooled" and adj in ("none", "size"):
            if full or variant in ("clean", "nocav", "chem"): kinds.append(("beta", g))
            gt = g.dropna(subset=["tot"]).copy(); gt["rho"] = gt["tot"]
        for kind, gg in kinds:
            if kind == "rho":
                ll = U.lab_level(gg.dropna(subset=["rho"]), "rho")
            else:
                ll = U.lab_level(gg.dropna(subset=["beta", "se_beta"]), "beta")
            pl = U.pool(ll, kind)
            if pl is None: continue
            los = []
            if full and adj in ("none", "size", "between") and kind == "rho" and len(ll) >= 3:
                for lab in ll.lab:
                    p2 = U.pool(ll[ll.lab != lab], kind)
                    if p2: los.append(p2["est"])
            pl.update(arm=arm, variant=variant, defn=defn, adj=adj, feature=feat, kind=kind, n_blocks=len(gg), n_lipids=int(gg.n.sum()),
                      n_series=int(gg.n_series.sum()), lolo_min=min(los) if los else np.nan, lolo_max=max(los) if los else np.nan)
            rows.append(pl)
            if kind == "rho":
                l2 = ll.copy(); l2["arm"] = arm; l2["variant"] = variant; l2["defn"] = defn; l2["adj"] = adj; l2["feature"] = feat; labrows.append(l2)
        if gt is not None and len(gt):
            ll = U.lab_level(gt, "rho"); pl = U.pool(ll, "rho")
            if pl:
                los = [U.pool(ll[ll.lab != lab], "rho")["est"] for lab in ll.lab] if (full and len(ll) >= 3) else []
                pl.update(arm=arm, variant=variant, defn=defn, adj=adj + "_tot", feature=feat, kind="rho", n_blocks=len(gt), n_lipids=int(gt.n.sum()),
                          n_series=int(gt.n_series.sum()), lolo_min=min(los) if los else np.nan, lolo_max=max(los) if los else np.nan)
                rows.append(pl)
                l2 = ll.copy(); l2["arm"] = arm; l2["variant"] = variant; l2["defn"] = defn; l2["adj"] = adj + "_tot"; l2["feature"] = feat; labrows.append(l2)
    return rows, labrows


if __name__ == "__main__":
    from multiprocessing import Pool
    B = pd.read_csv(os.path.join(U.R, "u02_blocks.csv.gz"))
    print(B.shape, flush=True)
    jobs = [(k, g) for k, g in B.groupby(["arm", "variant", "defn"], sort=False)]
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = p.map(chunk, jobs, chunksize=1)
    rows = [r for rr, _ in res for r in rr]; labrows = [l for _, ll in res for l in ll]
    A = pd.DataFrame(rows)
    # BH within arm x variant x defn x adj x kind over features with >=3 labs
    A["q"] = np.nan
    for k, g in A.groupby(["arm", "variant", "defn", "adj", "kind"]):
        ok = g.n_labs >= 3
        qq = U.bh(g.p.where(ok)); A.loc[g.index, "q"] = qq
    A["family_size"] = A.groupby(["arm", "variant", "defn", "adj", "kind"]).feature.transform(lambda s: s.size)
    A.to_csv(os.path.join(U.R, "u03_agg.csv"), index=False)
    LL = pd.concat(labrows); LL.to_csv(os.path.join(U.R, "u03_lab_rho.csv.gz"), index=False, compression="gzip")
    print("agg done", A.shape, flush=True)

    # ---- lab-split validation (vitro & vivo; adj none & size; variant all): >=400 splits
    rng = np.random.default_rng(20261124)
    out = []
    for (arm, defn, adj), g in LL[(LL.variant == "all") & LL.adj.isin(["none", "size"]) & (LL.defn != "pooled")].groupby(["arm", "defn", "adj"]):
        labs = sorted(g.lab.unique())
        if len(labs) < 6: continue
        gi = {f: x[["lab", "z", "v"]].reset_index(drop=True) for f, x in g.groupby("feature")}
        # also like-for-like pooled (adj+'_tot') for pooled-vs-within comparison
        nsp = 250; hits = keep = rep = nsplit_used = 0
        for s in range(nsp):
            perm = rng.permutation(labs); half = len(labs) // 2
            da, db = set(perm[:half]), set(perm[half:2 * half] if len(labs) % 2 == 0 else perm[half:])
            res = []
            for f, x in gi.items():
                xa = x[x.lab.isin(da)]; xb = x[x.lab.isin(db)]
                if len(xa) < 3 or len(xb) < 3: continue
                pa = U.pool(xa, "rho"); pb = U.pool(xb, "rho")
                if pa and pb: res.append((f, pa["est"], pa["p"], pb["est"], pb["p"]))
            if not res: continue
            r = pd.DataFrame(res, columns=["f", "ea", "pa", "eb", "pb"]); r["qa"] = U.bh(r.pa)
            h = r[r.qa <= 0.10]; nsplit_used += 1
            hits += len(h); keep += int((np.sign(h.ea) == np.sign(h.eb)).sum()); rep += int(((np.sign(h.ea) == np.sign(h.eb)) & (h.pb < 0.05)).sum())
        out.append(dict(arm=arm, defn=defn, adj=adj, n_labs=len(labs), n_splits=nsplit_used, mean_hits_per_split=hits / max(nsplit_used, 1),
                        frac_sign_kept=keep / hits if hits else np.nan, frac_replicate_p05=rep / hits if hits else np.nan))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(os.path.join(U.R, "u03_labsplit.csv"), index=False)
