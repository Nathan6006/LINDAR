"""D03: per-block within-lipid lever effects (lipid fixed effects + recipe covariates), then lab-level RE meta.
Estimand: change in Experiment_value (within-experiment z) for the SAME ionizable lipid in the SAME block when the lever moves,
other recipe terms held at their covariate-adjusted values. Mixture constraint: mol% levers are exchanges (IL replaces CHL, etc.).
Outputs: outputs/cache/d03_block_effects.csv, d03_meta.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_common import *
import warnings; warnings.filterwarnings("ignore")

T = pd.read_csv(p3lib.OUT + "/d02_recipes.csv.gz", keep_default_na=False, na_values=[""])
for c in ["IL_molratio","HL_molratio","CHL_molratio","PEG_molratio","fifthcomponent_molratio","IL_to_nucleicacid_massratio","IL_to_nucleicacid_chargeratio","Dose_ug_nucleicacid","value"]:
    T[c] = pd.to_numeric(T[c], errors="coerce")
for c in ["HL_name","PEG_name","CHL_name","fifthcomponent_name"]:
    T[c] = T[c].fillna("NA").astype(str)
T["caveat"] = T.caveat.astype(bool)
MIN_N, MIN_REC = 8, 3

def numcols(g, slack):
    cols = {}
    cols["IL"] = g.IL_molratio.values / 10.0                 # per +10 mol%
    if slack == "CHL":
        cols["HL%"] = g.HL_molratio.values / 10.0
    else:
        cols["CHL%"] = g.CHL_molratio.values / 10.0
    cols["PEG%"] = g.PEG_molratio.values                       # per +1 mol%
    if g.fifthcomponent_molratio.fillna(0).abs().sum() > 0:
        cols["FIFTH%"] = g.fifthcomponent_molratio.fillna(0).values / 10.0
    for nm, c in [("log2_mass", "IL_to_nucleicacid_massratio"), ("log2_charge", "IL_to_nucleicacid_chargeratio"), ("log2_dose", "Dose_ug_nucleicacid")]:
        v = g[c].values.astype(float)
        if np.isfinite(v).all() and (v > 0).all(): cols[nm] = np.log2(v)
    return cols

def catcols(g, col, pre):
    lv = g[col].value_counts()
    lv = lv[lv >= MIN_REC]
    if len(lv) < 2: return {}, None, []
    ref = lv.index[0]
    cols = {f"{pre}={l}": (g[col].values == l).astype(float) for l in lv.index[1:]}
    # rows of levels not retained are kept with all dummies zero (merged with ref) -> avoid: caller drops them
    return cols, ref, list(lv.index)

def run_block(g, tag):
    out = []
    g = g.copy()
    nrec = g.groupby("lipid").size()
    g = g[g.lipid.isin(nrec[nrec >= 2].index)]
    if len(g) < MIN_N: return out
    for c in ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio"]:
        if g[c].isna().all(): g[c] = 0.0
    g["fifthcomponent_molratio"] = g.fifthcomponent_molratio.fillna(0.0)
    g = g.dropna(subset=["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio"])
    nrec = g.groupby("lipid").size(); g = g[g.lipid.isin(nrec[nrec >= 2].index)]
    if len(g) < MIN_N: return out
    base = dict(block=g.block.iloc[0], exp=g.exp.iloc[0], lab=g.lab.iloc[0], arm=g.arm.iloc[0], variant=tag)
    lip = pd.factorize(g.lipid)[0]
    # keep categorical levels with >=MIN_REC; drop rows of rare levels
    for c in ["HL_name", "PEG_name", "CHL_name"]:
        vc = g[c].value_counts()
        rare = vc[vc < MIN_REC].index
        if len(vc) > 1 and len(rare): g = g[~g[c].isin(rare)]
    lip = pd.factorize(g.lipid)[0]
    nrec = g.groupby("lipid").size(); g = g[g.lipid.isin(nrec[nrec >= 2].index)]; lip = pd.factorize(g.lipid)[0]
    if len(g) < MIN_N: return out
    y = g.value.values
    cat = {}; refs = {}; levs = {}
    for c, pre in [("HL_name", "HL"), ("PEG_name", "PEG"), ("CHL_name", "CHL")]:
        cc, ref, lv = catcols(g, c, pre); cat[c] = cc; refs[c] = ref; levs[c] = lv
    for slack in ("CHL", "HL"):
        num = numcols(g, slack)
        cols = {}; 
        for c in ["HL_name", "PEG_name", "CHL_name"]: cols.update(cat[c])
        cols.update(num)
        names = list(cols); X = np.column_stack([cols[k] for k in names]) if names else np.zeros((len(g), 0))
        if X.shape[1] == 0: continue
        f = fe_ols(y, X, lip, names)
        if f is None: continue
        info = dict(n=f["n"], n_lipids=f["L"], df=f["df"], dropped=",".join(f["dropped"]))
        # numeric levers
        for k in num:
            if k in f["beta"]:
                b, se = contrast(f, k)
                sdx = float(np.std(f["Xd"][:, f["nm"].index(k)]))
                out.append({**base, **info, "lever": k, "slack": slack, "model": "adj", "b": b, "se": se, "vif": f["vif"][k], "sdx": sdx})
        # categorical contrasts only once (slack CHL model)
        if slack == "CHL":
            for c, pre in [("HL_name", "HL"), ("PEG_name", "PEG"), ("CHL_name", "CHL")]:
                lv = levs[c]
                if len(lv) < 2: continue
                for i in range(len(lv)):
                    for j in range(i + 1, len(lv)):
                        A, B = lv[i], lv[j]
                        pos = None if A == refs[c] else f"{pre}={A}"
                        neg = None if B == refs[c] else f"{pre}={B}"
                        if (pos is not None and pos not in f["beta"]) or (neg is not None and neg not in f["beta"]): continue
                        ps = [pos] if pos else []; ns = [neg] if neg else []
                        if not ps and not ns: continue
                        # contrast A-B
                        nm = f["nm"]; cv = pd.Series(0.0, index=nm)
                        for q in ps: cv[q] += 1
                        for q in ns: cv[q] -= 1
                        b = float(cv.values @ np.array([f["beta"][k] for k in nm])); se = float(np.sqrt(max(cv.values @ f["V"].values @ cv.values, 0)))
                        n_a = int((g[c] == A).sum()); n_b = int((g[c] == B).sum())
                        out.append({**base, **info, "lever": f"{pre}:{A}-{B}", "slack": "CHL", "model": "adj", "b": b, "se": se, "vif": max([f["vif"][q] for q in ps + ns]), "nA": n_a, "nB": n_b})
                        # raw contrast: lipid FE + that factor only
                        sub = {k: v for k, v in cat[c].items()}
                        Xr = np.column_stack(list(sub.values())); fr = fe_ols(y, Xr, lip, list(sub))
                        if fr is not None:
                            cvr = pd.Series(0.0, index=fr["nm"]); ok = True
                            for q in ps:
                                if q in cvr.index: cvr[q] += 1
                                else: ok = False
                            for q in ns:
                                if q in cvr.index: cvr[q] -= 1
                                else: ok = False
                            if ok:
                                br = float(cvr.values @ np.array([fr["beta"][k] for k in fr["nm"]])); ser = float(np.sqrt(max(cvr.values @ fr["V"].values @ cvr.values, 0)))
                                out.append({**base, **info, "lever": f"{pre}:{A}-{B}", "slack": "CHL", "model": "raw", "b": br, "se": ser, "vif": 1.0, "nA": n_a, "nB": n_b})
        # marginal slope for numeric levers (lever alone + lipid FE) and partial Spearman
        if slack == "CHL":
            for k in num:
                if k not in f["beta"]: continue
                fr = fe_ols(y, num[k][:, None], lip, [k])
                if fr is not None:
                    b, se = contrast(fr, k)
                    out.append({**base, "n": fr["n"], "n_lipids": fr["L"], "df": fr["df"], "lever": k, "slack": slack, "model": "marginal", "b": b, "se": se, "vif": 1.0})
                # partial rho on ranks, controlling for all other retained columns (incl. categorical dummies)
                oth = [j for j in f["nm"] if j != k]
                R_ = lambda a: stats.rankdata(a)
                yr = demean(R_(y), lip); xr = demean(R_(num[k]), lip)
                Z = demean(np.column_stack([R_(cols[j]) for j in oth]), lip) if oth else None
                if Z is not None and Z.shape[1]:
                    kk, _ = indep_cols(Z, oth); Z = Z[:, kk]
                    if Z.shape[1]:
                        yr = yr - Z @ np.linalg.lstsq(Z, yr, rcond=None)[0]; xr = xr - Z @ np.linalg.lstsq(Z, xr, rcond=None)[0]
                if np.std(xr) > 1e-9 and np.std(yr) > 1e-9:
                    out.append({**base, "n": len(y), "n_lipids": len(np.unique(lip)), "df": f["df"], "lever": k, "slack": slack, "model": "partial_rho", "b": float(np.corrcoef(xr, yr)[0, 1]), "se": np.nan, "vif": np.nan})
    return out

VARIANTS = {"all": lambda t: t, "clean": lambda t: t[t.clean == 1], "nocaveat": lambda t: t[~t.caveat],
            "chemaxis": lambda t: t[t.dax == "chemistry"], "no_mao": lambda t: t[t.lab != "Mao HQ"]}
rows = []
for tag, fn in VARIANTS.items():
    t = fn(T)
    for bk, g in t.groupby("block"):
        rows += run_block(g, tag)
E = pd.DataFrame(rows)
E.to_csv(p3lib.OUT + "/d03_block_effects.csv", index=False)
print(E.groupby(["variant", "model"]).size().unstack())
print(E[(E.variant == "all") & (E.model == "adj")].groupby(["arm", "lever"]).agg(blocks=("block", "nunique"), labs=("lab", "nunique"), lipids=("n_lipids", "sum")).to_string())
