"""Stream N step 2: run the pre-declared rules (inputs/n_rules.md) through one protocol.
Outputs: outputs/cache/n01_labtables.csv.gz, outputs/cache/n01_summary.csv (all rule x arm x cohort x adj), outputs/cache/n01_blocks.csv.gz
Run: python3 -I results/06_structure_activity/scripts/n01_run_scorecard.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import n_core as C, n_form as F, p3lib

RES = p3lib.OUT
SIGN = {r: +1 for r in list(C.MOL) + list(F.FORM)}
SIGN.update({"N10": -1, "N20": -1, "N38": +1, "N39a": +1, "N39b": +1, "N40": +1, "N41": -1})
NONINF = {"N01": -0.10}
FAMILY_EXCL = {"C1", "P1", "P2", "P3"}
NAMES = {}
ORDER = ["N%02d" % i for i in range(1, 42)]
MOLR = [r for r in C.MOL if r.startswith("N")] + ["P1", "P2", "P3"]
FORMR = [r for r in F.FORM]

labrows, summ, blockrows = [], [], []

def record(rid, arm, cohort, adj, scale, b, lipids=None):
    if b is None or len(b) == 0:
        L = pd.DataFrame(columns=["lab", "z", "v", "nb"])
    else:
        L = C.lab_table(b, scale)
        for _, rr in b.iterrows():
            pass
    s = SIGN.get(rid, +1)
    r = C.summarize(L, s, scale) if len(L) else dict(K=0, n_blocks=0)
    r.update(rule=rid, arm=arm, cohort=cohort, adj=adj, scale=scale, s=s,
             n_lipids_cells=int(b.n.sum()) if b is not None and len(b) else 0, n_lipids_distinct=lipids if lipids is not None else np.nan)
    summ.append(r)
    for _, l in L.iterrows():
        labrows.append(dict(rule=rid, arm=arm, cohort=cohort, adj=adj, scale=scale, lab=l.lab, z=l.z, v=l.v, nb=l.nb))
    if b is not None and len(b) and cohort == "all" and adj == "raw":
        bb = b.copy(); bb["rule"] = rid; bb["arm"] = arm; bb["scale"] = scale
        blockrows.append(bb)

def distinct_lipids(rid, arm):
    xfun, binary = C.MOL[rid]
    t = C.scope(rid, arm, C.lipid_tab(arm, "all"))
    S = set()
    for bk, g in t.groupby("eblock", sort=False):
        x = np.asarray(xfun(g), float)
        if C.mol_block(x, g.value.values.astype(float), [], binary):
            S.update(g.IL_SMILES.values[np.isfinite(x)])
    return len(S)

t0 = time.time()
for arm in ("vitro", "vivo"):
    for cohort in C.COHORTS:
        for rid in MOLR:
            for adj in C.ADJS:
                b = C.blocks_for_rule(rid, arm, cohort, adj)
                if b is None: continue
                lip = distinct_lipids(rid, arm) if (cohort == "all" and adj == "raw") else None
                record(rid, arm, cohort, adj, "rho", b, lip)
                if cohort == "all" and adj == "raw" and len(b):
                    record(rid, arm, cohort, "raw", "beta", b[["block", "lab", "beta", "se", "n", "rho"]], lip)
        for rid in FORMR:
            for adj, matched in (("raw", False), ("A1", True)):
                b = F.form_blocks(rid, arm, cohort, matched)
                record(rid, arm, cohort, adj, "beta", b)
    print(arm, "done", round(time.time() - t0), "s", flush=True)

# ---------------------------------------------------------------- meta rules
E1 = pd.read_csv(os.path.join(RES, "e01_pairs_same_pub.csv.gz"))
for cohort, flt in (("all", "all"), ("clean", "audit_clean"), ("chem", "chemistry_only"), ("nocav", "drop_caveat")):
    p = E1[(E1["filter"] == flt) & (E1.grain == "fine")].rename(columns={"lab_vitro": "lab"}).copy()
    p["block"] = p.vitro_block + "||" + p.vivo_block
    record("N38", "cross", cohort, "raw", "rho", p[["block", "lab", "rho", "n"]], len(p))
E3 = pd.read_csv(os.path.join(RES, "e03_pairs_all.csv"))
E3 = E3[E3.variant == "all"].copy(); E3["lab"] = E3.lab
hep = E3[(E3.cell_class == "hepatocyte_like") & (E3.organ == "liver")]
record("N39a", "cross", "all", "raw", "rho", hep[["vitro_block", "lab", "rho", "n"]].rename(columns={"vitro_block": "block"}), len(hep))
# N39b: hepatic minus non-hepatic pair rho against liver, within lab
liv = E3[E3.organ == "liver"].copy(); liv["z"] = np.arctanh(np.clip(liv.rho, -0.999, 0.999)); liv["w"] = (liv.n - 3).clip(lower=1)
liv["hep"] = liv.cell_class == "hepatocyte_like"
rows39 = []
for lab, g in liv.groupby("lab"):
    a, bq = g[g.hep], g[~g.hep]
    if len(a) and len(bq):
        za = np.average(a.z, weights=a.w); zb = np.average(bq.z, weights=bq.w)
        rows39.append(dict(lab=lab, z=za - zb, v=1 / a.w.sum() + 1 / bq.w.sum(), nb=len(g)))
L39 = pd.DataFrame(rows39, columns=["lab", "z", "v", "nb"])
r = C.summarize(L39, +1, "rho") if len(L39) else dict(K=0, n_blocks=0)
r.update(rule="N39b", arm="cross", cohort="all", adj="raw", scale="rho", s=1, n_lipids_cells=len(liv), n_lipids_distinct=len(liv)); summ.append(r)
for _, l in L39.iterrows(): labrows.append(dict(rule="N39b", arm="cross", cohort="all", adj="raw", scale="rho", lab=l.lab, z=l.z, v=l.v, nb=l.nb))

# N40 SM-102 minus MC3, same block
NM = {"sm-102": "SM", "dlin-mc3-dma": "MC3"}
for arm in ("vitro", "vivo"):
    for cohort in C.COHORTS:
        t = C.lipid_tab(arm, cohort)
        t = t.assign(nm=t.il_name.str.casefold().map(NM)).dropna(subset=["nm"])
        rws = []
        for bk, g in t.groupby("eblock"):
            if set(g.nm) == {"SM", "MC3"}:
                d = g[g.nm == "SM"].value.mean() - g[g.nm == "MC3"].value.mean()
                rws.append(dict(block=bk, lab=g.lab.iloc[0], d=d))
        bd = pd.DataFrame(rws, columns=["block", "lab", "d"])
        if len(bd):
            L = bd.groupby("lab").agg(z=("d", "mean"), nb=("d", "size")).reset_index(); L["v"] = 1e-6
        else:
            L = pd.DataFrame(columns=["lab", "z", "v", "nb"])
        r = C.summarize(L, +1, "beta") if len(L) else dict(K=0, n_blocks=0)
        r.update(rule="N40", arm=arm, cohort=cohort, adj="raw", scale="beta", s=1, n_lipids_cells=len(bd), n_lipids_distinct=2); summ.append(r)
        for _, l in L.iterrows(): labrows.append(dict(rule="N40", arm=arm, cohort=cohort, adj="raw", scale="beta", lab=l.lab, z=l.z, v=l.v, nb=l.nb))

# N41 cargo moderation of LogP slope (siRNA minus mRNA), all cohort only
for arm in ("vitro", "vivo"):
    t = C.lipid_tab(arm, "all")
    bl = {}
    for bk, g in t.groupby("eblock"):
        cg = g.cargo.iloc[0].casefold()
        if cg not in ("sirna", "mrna"): continue
        m = C.mol_block(g.LogP.values.astype(float), g.value.values.astype(float), [], False)
        if m: bl[bk] = dict(block=bk, lab=g.lab.iloc[0], cargo=cg, **m)
    bl = pd.DataFrame(bl.values())
    res = {}
    for cg in ("sirna", "mrna"):
        sub = bl[bl.cargo == cg] if len(bl) else bl
        L = C.lab_table(sub, "rho") if len(sub) else pd.DataFrame(columns=["lab", "z", "v", "nb"])
        res[cg] = (L, C.re_hk(L.z.values, L.v.values) if len(L) >= 2 else None)
        for _, l in L.iterrows(): labrows.append(dict(rule="N41", arm=arm, cohort="all", adj="raw:" + cg, scale="rho", lab=l.lab, z=l.z, v=l.v, nb=l.nb))
    Ks, Km = len(res["sirna"][0]), len(res["mrna"][0])
    r = dict(K=min(Ks, Km), K_sirna=Ks, K_mrna=Km, n_blocks=len(bl))
    if Ks >= 3 and Km >= 3:
        hs, hm = res["sirna"][1], res["mrna"][1]
        d = hs["mu"] - hm["mu"]; se = np.sqrt(hs["se"] ** 2 + hm["se"] ** 2); df = Ks + Km - 2
        tcrit = stats.t.ppf(0.975, df)
        r.update(mu=d, lo=d - tcrit * se, hi=d + tcrit * se, p=float(2 * stats.t.sf(abs(d / se), df)), I2=np.nan,
                 labs_pos=0, labs_neg=0, f_pred=np.nan, p_sign_1s=np.nan, mu_rho=float(np.tanh(d)))
    r.update(rule="N41", arm=arm, cohort="all", adj="raw", scale="rho", s=-1, n_lipids_cells=len(bl), n_lipids_distinct=np.nan); summ.append(r)

S = pd.DataFrame(summ)
# ---------------------------------------------------------------- BH families and verdicts
S["q"] = np.nan
for key, g in S[(S.scale != "beta") | S.rule.str.startswith(("N3", "C1", "N40", "N41")) | S.rule.isin(F.FORM)].groupby(["arm", "cohort", "adj"]):
    pass
S["primary"] = ((S.scale == "rho") & S.rule.str.match(r"^(N0\d|N1\d|N2\d|P\d|N38|N39)")) | \
               ((S.scale == "beta") & (S.rule.isin(list(F.FORM)) | S.rule.isin(["N40"])))
S.loc[(S.rule == "N41"), "primary"] = True
S["in_family"] = S.primary & ~S.rule.isin(FAMILY_EXCL) & (S.K >= 3) & S.p.notna()
for key, g in S[S.in_family].groupby(["arm", "cohort", "adj"]):
    S.loc[g.index, "q"] = C.bh(g.p.values)
S["verdict"] = ""
for i, r in S[S.primary].iterrows():
    q = r.q if np.isfinite(r.q) else (0.0 if r.rule in FAMILY_EXCL else 1.0)
    rr = r.dropna().to_dict()
    if r.rule in FAMILY_EXCL: q = 0.0   # controls: verdict on the other criteria only (q not applicable)
    S.loc[i, "verdict"] = C.verdict(rr, r.s, q, NONINF.get(r.rule))
S.to_csv(os.path.join(RES, "n01_summary.csv"), index=False)
pd.DataFrame(labrows).to_csv(os.path.join(RES, "n01_labtables.csv.gz"), index=False, compression="gzip")
pd.concat(blockrows).to_csv(os.path.join(RES, "n01_blocks.csv.gz"), index=False, compression="gzip")
print(S[S.primary & (S.cohort == "all") & (S.adj == "raw")][["rule", "arm", "K", "mu", "p", "q", "verdict"]].to_string())
print("done", round(time.time() - t0), "s")
