"""C05 catalogue of transformations: pair observations -> class -> block -> lab -> RE, with the sensitivity variants.
Run:  python3 -I results/06_structure_activity/scripts/c05_catalog.py        (reads outputs/cache/c01_pairs_generic.csv.gz, outputs/cache/c02_pairs_nf.csv.gz)
Outputs: outputs/cache/c05_catalog.csv (one row per class x arm x variant), outputs/cache/c05_pairs_summary.json,
         outputs/cache/c05_splitval.json (lab-split discovery/validation), outputs/cache/c05_obs_named.csv.gz (obs of named classes, for c07).
Primary estimand: strict same-recipe pairs, bound-censored cells excluded, delta = value(E) - value(L) in block-z units;
alt effect = within-block percentile delta.  Variants: pct, loose, incl_bound, nocav, clean, chem.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import p3lib, p3meta, c_common, c03_obs, c04_agg

t0 = time.time()
RNG = np.random.default_rng(20261124)
MIN_LABS_CATALOG = 2
clean = set(p3lib.audited_clean_experiments())


def load_pairs():
    g = pd.read_csv(os.path.join(p3lib.OUT, "c01_pairs_generic.csv.gz"))
    g["pid"] = "G" + g.index.astype(str)
    g["key"] = g.transformation + " @" + g.site.astype(str)
    g["engine"] = "G"
    s = pd.read_csv(os.path.join(p3lib.OUT, "c02_pairs_nf.csv.gz"))
    s["pid"] = "S" + s.index.astype(str)
    s["key"] = s.label + np.where(s.nsites == 1, " 1site", " 2+sites")
    s["engine"] = "S"
    s["nvar"] = np.nan; s["site"] = ""
    P = pd.concat([g[["pid", "molL", "molE", "key", "engine", "nvar", "site"]],
                   s[["pid", "molL", "molE", "key", "engine", "nvar", "site", "start", "rule"]]], ignore_index=True)
    return P


def variants(o):
    ok = o.dz_strict.notna()
    V = {}
    prim = ok & ~o.bound_strict
    V["primary"] = (prim, "dz_strict")
    V["pct"] = (prim & o.dp_strict.notna(), "dp_strict")
    V["loose"] = (~o.bound_loose, "dz_loose")
    V["incl_bound"] = (ok, "dz_strict")
    V["nocav"] = (prim & ~o.cav_strict, "dz_strict")
    V["clean"] = (prim & o.clean, "dz_strict")
    V["chem"] = (prim & o.chem, "dz_strict")
    return V


def run_variant(o, mask, col, keys=None):
    x = o[mask].copy()
    x["delta"] = x[col]
    x = x[np.isfinite(x.delta)]
    if keys is not None: x = x[x.key.isin(keys)]
    x["lab"] = x["lab"].astype(str)
    lt = c04_agg.lab_table(x)
    return x, lt


def main():
    P = load_pairs()
    print("pairs", len(P), P.engine.value_counts().to_dict(), flush=True)
    summ = {}
    allrows = []
    named_obs = []
    split_in = {}
    for arm in ("vitro", "vivo"):
        o = c03_obs.build_obs(P, arm, clean).merge(P[["pid", "key", "engine", "nvar", "start", "rule"]], on="pid")
        print(arm, "obs", len(o), "t", round(time.time() - t0), flush=True)
        V = variants(o)
        # keys with >= MIN_LABS_CATALOG labs in primary
        m, col = V["primary"]
        labs_per = o[m].groupby("key").lab.nunique()
        keys = set(labs_per[labs_per >= MIN_LABS_CATALOG].index)
        summ[arm] = dict(n_obs=int(len(o)), n_pairs=int(o.pid.nunique()), n_blocks=int(o.block.nunique()), n_labs=int(o.lab.nunique()),
                         n_obs_strict=int(o.dz_strict.notna().sum()), n_obs_strict_primary=int(m.sum()),
                         n_obs_bound_excluded=int((o.dz_strict.notna() & o.bound_strict).sum()),
                         n_keys_primary_ge2labs=len(keys),
                         n_keys_primary_ge3labs=int((labs_per >= 3).sum()), n_keys_any=int(o[m].key.nunique()),
                         n_obs_loose=int(len(o)))
        for vn, (mask, col) in V.items():
            x, lt = run_variant(o, mask, col, keys)
            if vn == "primary":
                split_in[arm] = lt.copy()
                lt.to_csv(os.path.join(p3lib.OUT, f"c05_labtable_primary_{arm}.csv.gz"), index=False, compression="gzip")
                summ[arm]["obs_strict_primary_by_lab"] = o[m].groupby("lab").size().sort_values(ascending=False).to_dict()
                summ[arm]["pairs_strict_primary_by_lab"] = o[m].groupby("lab").pid.nunique().sort_values(ascending=False).to_dict()
                named = x[x.engine == "S"]
                named_obs.append(named[["arm", "key", "pid", "molL", "molE", "block", "lab", "exp", "model", "HL", "delta", "dp_strict",
                                        "start", "n_recipes"]].assign(vkind="primary"))
                # also keep top generic keys obs for modifier analysis (>=3 labs)
            rows = []
            for (k, a), g in lt.groupby(["key", "arm"]):
                s = c04_agg.summarize(g, rng=RNG)
                s.update(key=k, arm=a, variant=vn); rows.append(s)
            r = pd.DataFrame(rows)
            allrows.append(r)
            print(arm, vn, "classes", len(r), "t", round(time.time() - t0), flush=True)
        if arm == "vitro":
            gx = o[V["primary"][0] & (o.engine == "G")]
            gk = gx.groupby("key").lab.nunique(); gk = set(gk[gk >= 4].index)
            named_obs.append(gx[gx.key.isin(gk)].assign(delta=lambda d: d.dz_strict)[["arm", "key", "pid", "molL", "molE", "block", "lab", "exp", "model", "HL", "delta", "dp_strict", "start", "n_recipes"]].assign(vkind="primary"))
    cat = pd.concat(allrows, ignore_index=True)
    cat.to_csv(os.path.join(p3lib.OUT, "c05_catalog.csv"), index=False)
    pd.concat(named_obs, ignore_index=True).to_csv(os.path.join(p3lib.OUT, "c05_obs_named.csv.gz"), index=False, compression="gzip")
    json.dump(summ, open(os.path.join(p3lib.OUT, "c05_pairs_summary.json"), "w"), indent=1)
    # ---------- lab-split discovery / validation (primary variant, classes with >=3 labs in total)
    res = {}
    for arm, lt in split_in.items():
        labs = np.array(sorted(lt.lab.unique()))
        keys = lt.groupby("key").lab.nunique()
        keys = list(keys[keys >= 3].index)
        by = {k: g for k, g in lt[lt.key.isin(keys)].groupby("key")}
        nsp = 400
        acc = {m: dict(disc=0, val=0, sign=0, sign_p05=0, val3=0, sign3=0, sign_p05_3=0) for m in ("hk", "z")}
        for _ in range(nsp):
            perm = RNG.permutation(labs); A = set(perm[: len(perm) // 2]); B = set(perm[len(perm) // 2:])
            for k, g in by.items():
                ga = g[g.lab.isin(A)]; gb = g[g.lab.isin(B)]
                if len(ga) < 2: continue
                ra = c04_agg.re_hk(ga.est.values, ga["var"].values)
                for m, pa in (("hk", ra["p"]), ("z", ra["p_z"])):
                    if not (pa < 0.05): continue
                    acc[m]["disc"] += 1
                    if len(gb) < 2: continue
                    rb = c04_agg.re_hk(gb.est.values, gb["var"].values)
                    pb = rb["p"] if m == "hk" else rb["p_z"]
                    same = np.sign(rb["mu"]) == np.sign(ra["mu"])
                    acc[m]["val"] += 1; acc[m]["sign"] += int(same); acc[m]["sign_p05"] += int(same and pb < 0.05)
                    if len(gb) >= 3:
                        acc[m]["val3"] += 1; acc[m]["sign3"] += int(same); acc[m]["sign_p05_3"] += int(same and pb < 0.05)
        res[arm] = dict(family_size=len(keys), n_splits=nsp, labs=len(labs),
                        **{f"{m}_{kk}": v for m, d in acc.items() for kk, v in d.items()},
                        **{f"{m}_frac_same_sign": d["sign"] / max(1, d["val"]) for m, d in acc.items()},
                        **{f"{m}_frac_same_sign_p05": d["sign_p05"] / max(1, d["val"]) for m, d in acc.items()},
                        **{f"{m}_frac_same_sign_val3": d["sign3"] / max(1, d["val3"]) for m, d in acc.items()},
                        **{f"{m}_frac_same_sign_p05_val3": d["sign_p05_3"] / max(1, d["val3"]) for m, d in acc.items()},
                        note="discovery = random half of labs, hit = RE p<0.05 (hk = Hartung-Knapp t; z = DL normal) with >=2 labs in the half; validation = other half with >=2 labs (val3: >=3 labs): same sign / same sign and p<0.05 in that half. _disc counts all discovery hits, _val those that had a validation half with >=2 labs.")
    json.dump(res, open(os.path.join(p3lib.OUT, "c05_splitval.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)); print("done", round(time.time() - t0))


if __name__ == "__main__":
    main()
