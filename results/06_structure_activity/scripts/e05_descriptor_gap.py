"""E05: descriptor sign comparison in vitro vs in vivo (lab-level pooled within-block Spearman), the 'gap' = rho_vivo - rho_vitro
(Fisher-z difference of two lab-level random-effects estimates; plus a paired common-lab estimate), by organ/target, route.
Own block definition (e_common): vivo block includes Model_type. One estimate per block (lipid-level median value), min 15 lipids
(10 as sensitivity). Family = all features (stored + RDKit, ~78). BH within each (stratum, adj). Lab-split validation >=200 splits."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta, e_common as ec

FEATS = ec.feature_list()
SKIP_ADJ = {"Heavy.Atoms", "heavy", "heavy_ctrl"}


def block_table(arm, adj=False, min_n=15, **kw):
    t = ec.lipid_tab(arm, **kw)
    rows = []
    for bk, g in t.groupby("eblock", sort=False):
        if len(g) < min_n: continue
        v = g.value.values; h = g["Heavy.Atoms"].values.astype(float)
        meta = dict(eblock=bk, lab=g.lab.iloc[0], exp=g.exp.iloc[0], target=g.target.iloc[0], route=g.route.iloc[0], model=g.model.iloc[0], n=len(g))
        for f in FEATS:
            if f not in g.columns: continue
            if adj:
                if f in SKIP_ADJ: continue
                r = ec.partial_multi(g[f].values.astype(float), v, h, min_n)
            else:
                x = g[f].values.astype(float); m = np.isfinite(x)
                r = p3meta.rho_block(x, v, min_n)
            if r: rows.append(dict(meta, feature=f, rho=r[0], nf=r[1]))
    b = pd.DataFrame(rows)
    b["cell_class"] = b.model.map(ec.CELL_CLASS).fillna("other") if arm == "vitro" else ""
    return b


def lab_z(b):
    b = b.copy(); b["z"] = np.arctanh(np.clip(b.rho, -.999, .999)); b["w"] = (b.nf - 3).clip(lower=1)
    b["zw"] = b.z * b.w
    g = b.groupby(["feature", "lab"]).agg(zw=("zw", "sum"), w=("w", "sum"), nb=("rho", "size")).reset_index()
    g["z"] = g.zw / g.w
    return g[["feature", "lab", "z", "w", "nb"]]


def re_feature(lz):
    out = []
    for f, g in lz.groupby("feature"):
        k = len(g)
        if k == 0: continue
        if k > 1:
            mu, se, tau2, I2 = p3meta.re_meta(g.z.values, 1 / g.w.values)
        else:
            mu, se, tau2, I2 = g.z.iloc[0], np.nan, 0.0, 0.0
        p = 2 * stats.norm.sf(abs(mu / se)) if se and np.isfinite(se) and se > 0 else np.nan
        out.append(dict(feature=f, z=mu, se=se, tau2=tau2, I2=I2, rho=np.tanh(mu), p=p, labs=k, labs_pos=int((g.z > 0).sum()), labs_neg=int((g.z < 0).sum()), nb=int(g.nb.sum())))
    return pd.DataFrame(out).set_index("feature")


def gap(re_a, re_b):
    """b - a (vivo - vitro)"""
    j = re_a.join(re_b, lsuffix="_vitro", rsuffix="_vivo", how="inner")
    j["gap_z"] = j.z_vivo - j.z_vitro
    j["gap_se"] = np.sqrt(j.se_vitro ** 2 + j.se_vivo ** 2)
    j["gap_rho"] = j.rho_vivo - j.rho_vitro
    j["gap_p"] = 2 * stats.norm.sf(np.abs(j.gap_z / j.gap_se))
    j["gap_q"] = p3meta.bh(j.gap_p.fillna(1).values)
    j["q_vitro"] = p3meta.bh(j.p_vitro.fillna(1).values); j["q_vivo"] = p3meta.bh(j.p_vivo.fillna(1).values)
    return j


def klass(r, alpha=0.05):
    sv, sw = r.p_vitro < alpha, r.p_vivo < alpha
    if sv and sw and np.sign(r.rho_vitro) == np.sign(r.rho_vivo): return "both_same_sign" if r.gap_p >= alpha else "both_same_sign_but_magnitude_differs"
    if sv and sw: return "flip"
    if sv and not sw: return "vitro_only" if r.gap_p < alpha else "vitro_only_gap_ns"
    if sw and not sv: return "vivo_only" if r.gap_p < alpha else "vivo_only_gap_ns"
    return "neither"


def paired_common(lz_a, lz_b, B=2000, seed=3):
    """per feature, labs present in both arms: mean of (z_vivo - z_vitro); lab bootstrap CI"""
    rng = np.random.default_rng(seed); out = []
    A = lz_a.set_index(["feature", "lab"]).z; Bz = lz_b.set_index(["feature", "lab"]).z
    j = pd.concat([A.rename("a"), Bz.rename("b")], axis=1).dropna().reset_index()
    for f, g in j.groupby("feature"):
        d = (g.b - g.a).values; k = len(d)
        if k < 3: continue
        bs = np.array([d[rng.integers(0, k, k)].mean() for _ in range(B)])
        out.append(dict(feature=f, common_labs=k, paired_gap_z=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), labs_gap_pos=int((d > 0).sum()),
                        t_p=stats.ttest_1samp(d, 0).pvalue))
    return pd.DataFrame(out).set_index("feature") if out else pd.DataFrame(columns=["common_labs", "paired_gap_z", "lo", "hi", "labs_gap_pos", "t_p"], index=pd.Index([], name="feature"))


def strata_vivo(b):
    S = {"all": b}
    for k, fn in ec.ORGAN_GROUPS.items(): S["organ:" + k] = b[b.target.map(fn)]
    for r, nm in (("intravenous", "IV"), ("intramuscular", "IM"), ("intradermal", "ID")): S["route:" + nm] = b[b.route == r]
    S["model:B6"] = b[b.model == "Mouse_B6"]; S["model:BALBc"] = b[b.model == "Mouse_BALBc"]; S["model:ICR"] = b[b.model == "Mouse_ICR"]
    return S


def strata_vitro(b):
    S = {"all": b}
    for c in ("hepatocyte_like", "immune_APC", "T_B_lymphoid", "epithelial_cancer", "muscle"): S["cellclass:" + c] = b[b.cell_class == c]
    return S


def lab_split(lzA, lzB, nsp=300, seed=11, q=0.1):
    """random lab halves (each lab to discovery or validation, p=.5; >=2 labs per arm per half). hit = gap_q<q in discovery; TESTABLE if an estimate exists
    in validation; kept = testable & same sign (& gap_p<.05)."""
    rng = np.random.default_rng(seed); labs = sorted(set(lzA.lab) | set(lzB.lab)); rec = []
    for s in range(nsp):
        half = set(rng.choice(labs, len(labs) // 2, replace=False))
        def sub(lz, inn): return lz[lz.lab.isin(half) == inn]
        if min(sub(lzA, True).lab.nunique(), sub(lzB, True).lab.nunique(), sub(lzA, False).lab.nunique(), sub(lzB, False).lab.nunique()) < 2: continue
        gd = gap(re_feature(sub(lzA, True)), re_feature(sub(lzB, True))); gv = gap(re_feature(sub(lzA, False)), re_feature(sub(lzB, False)))
        if gd.empty or gv.empty: continue
        hits = gd[gd.gap_q < q]
        t = [h for h in hits.index if h in gv.index and np.isfinite(gv.loc[h, "gap_z"])]
        rec.append(dict(hits=len(hits), testable=len(t), sign_kept=sum(np.sign(gv.loc[h, "gap_z"]) == np.sign(gd.loc[h, "gap_z"]) for h in t),
                        p05_kept=sum((np.sign(gv.loc[h, "gap_z"]) == np.sign(gd.loc[h, "gap_z"])) and (gv.loc[h, "gap_p"] < .05) for h in t)))
    R = pd.DataFrame(rec)
    if R.empty: return dict(splits=0)
    tt = R.testable.sum()
    return dict(splits_used=len(R), mean_hits=float(R.hits.mean()), frac_hits_testable=float(tt / R.hits.sum()) if R.hits.sum() else np.nan,
                frac_sign_kept=float(R.sign_kept.sum() / tt) if tt else np.nan, frac_p05_kept=float(R.p05_kept.sum() / tt) if tt else np.nan, testable_hits_total=int(tt))


def loo_gap(lzA, lzB, feat):
    labs = sorted(set(lzA.lab) | set(lzB.lab)); out = []
    for l in labs:
        a = re_feature(lzA[(lzA.lab != l) & (lzA.feature == feat)]); b = re_feature(lzB[(lzB.lab != l) & (lzB.feature == feat)])
        if feat in a.index and feat in b.index: out.append(b.loc[feat, "z"] - a.loc[feat, "z"])
    return (float(np.tanh(min(out))) if out else np.nan, float(np.tanh(max(out))) if out else np.nan)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    clean = set(p3lib.audited_clean_experiments())
    VARS = {"all": {}, "audit_clean": dict(clean=clean), "chem_only": dict(chem_only=True), "drop_caveat": dict(drop_caveat=True)}
    tabs = {}
    for vn, kw in VARS.items():
        for adj in (False, True):
            for arm in ("vitro", "vivo"):
                tabs[(vn, adj, arm)] = block_table(arm, adj, **kw)
        print("built", vn, flush=True)
    tabs[("all_min10", False, "vitro")] = block_table("vitro", False, min_n=10); tabs[("all_min10", False, "vivo")] = block_table("vivo", False, min_n=10)
    # save block tables for reproducibility (small)
    allb = pd.concat([t.assign(variant=k[0], adj=k[1], arm=k[2]) for k, t in tabs.items()])
    allb.to_csv(os.path.join(ec.RES, "e05_block_rho.csv.gz"), index=False, compression="gzip")
    out = []; summ = []
    for (vn, adj), _ in {(k[0], k[1]): 0 for k in tabs}.items():
        bA, bB = tabs[(vn, adj, "vitro")], tabs[(vn, adj, "vivo")]
        SA, SB = strata_vitro(bA), strata_vivo(bB)
        vit_all = lab_z(SA["all"]); reA = re_feature(vit_all)
        for sn, sb in SB.items():
            if sb.empty: continue
            lzB = lab_z(sb); reB = re_feature(lzB)
            if reB.empty: continue
            j = gap(reA, reB); j["klass"] = j.apply(klass, axis=1)
            pc = paired_common(vit_all, lzB)
            j = j.join(pc, how="left")
            j["variant"] = vn; j["adj"] = adj; j["stratum"] = sn; j["vivo_labs"] = lzB.lab.nunique(); j["vivo_blocks"] = sb.eblock.nunique()
            out.append(j.reset_index())
            # headline lab-split + LOLO only for the primary strata
            if vn == "all" and sn in ("all", "organ:liver", "organ:spleen", "route:IV", "route:IM") :
                ls = lab_split(vit_all, lzB, 300 if sn in ("all", "route:IV") else 200); ls.update(variant=vn, adj=adj, stratum=sn); summ.append(ls)
                print(vn, adj, sn, ls, flush=True)
        # matched pairs vitro class vs vivo organ
        for va, vo in (("cellclass:hepatocyte_like", "organ:liver"), ("cellclass:immune_APC", "organ:spleen"), ("cellclass:muscle", "organ:muscle")):
            if va in SA and vo in SB and not SA[va].empty and not SB[vo].empty:
                lza, lzb = lab_z(SA[va]), lab_z(SB[vo]); j = gap(re_feature(lza), re_feature(lzb)); j["klass"] = j.apply(klass, axis=1)
                j = j.join(paired_common(lza, lzb), how="left"); j["variant"] = vn; j["adj"] = adj; j["stratum"] = f"MATCHED[{va}->{vo}]"
                j["vivo_labs"] = lzb.lab.nunique(); j["vivo_blocks"] = SB[vo].eblock.nunique(); out.append(j.reset_index())
    G = pd.concat(out); G.to_csv(os.path.join(ec.RES, "e05_gap_table.csv.gz"), index=False, compression="gzip")
    pd.DataFrame(summ).to_csv(os.path.join(ec.RES, "e05_labsplit.csv"), index=False)
    print("done")
