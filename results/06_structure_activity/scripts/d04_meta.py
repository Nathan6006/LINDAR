"""D04: lab-level random-effects meta of D03 block effects, with sensitivities, lipid counts, BH over the declared family, lab-split validation.
Outputs: outputs/cache/d04_meta.csv, d04_lab_estimates.csv, d04_split_validation.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_common import *
import warnings; warnings.filterwarnings("ignore")
E = pd.read_csv(p3lib.OUT + "/d03_block_effects.csv")
T = pd.read_csv(p3lib.OUT + "/d02_recipes.csv.gz", keep_default_na=False, na_values=[""])
ORDER = ["DOPE", "DSPC", "DOTAP", "DOPC", "DPYPE", "DOPG", "DDAB", "18PG", "14PA", "DMPC", "EggSM", "NA"]
def rank(n): return ORDER.index(n) if n in ORDER else 50
def canon(row):
    l = row.lever
    if ":" not in l: return l, 1
    pre, rest = l.split(":", 1)
    # find split A-B where both names exist: names may contain '-' (e.g. DMG-PEG2000); try all split points
    parts = rest.split("-"); cands = []
    for i in range(1, len(parts)):
        cands.append(("-".join(parts[:i]), "-".join(parts[i:])))
    # choose split where both sides are known level names from the recipe table
    lv = set(T[{"HL": "HL_name", "PEG": "PEG_name", "CHL": "CHL_name"}[pre]].astype(str))
    for A, B in cands:
        if A in lv and B in lv:
            if pre == "HL":
                if (rank(A), A) <= (rank(B), B): return f"{pre}:{A} - {B}", 1
                return f"{pre}:{B} - {A}", -1
            if A <= B: return f"{pre}:{A} - {B}", 1
            return f"{pre}:{B} - {A}", -1
    return l, 1
cc = E.apply(canon, axis=1, result_type="expand"); E["lever_c"] = cc[0]; E["sgn"] = cc[1]
E["sdx"] = E.sdx.fillna(1.0)
E["b"] = E.b * E.sgn   # partial_rho: sign flip only applies to pair contrasts, which have none
E.loc[E.model == "partial_rho", "b"] = E.loc[E.model == "partial_rho", "b"]

def paired_lipids(lever_c, blocks):
    """distinct lipids that carry the lever contrast inside the fitted blocks"""
    s = set()
    t = T[T.block.isin(blocks)]
    if ":" in lever_c:
        pre, rest = lever_c.split(":", 1); A, B = rest.split(" - ")
        col = {"HL": "HL_name", "PEG": "PEG_name", "CHL": "CHL_name"}[pre]
        for (bk, lp), g in t.groupby(["block", "lipid"]):
            if {A, B} <= set(g[col]): s.add(lp)
        return s
    col = {"IL": "IL_molratio", "HL%": "HL_molratio", "CHL%": "CHL_molratio", "PEG%": "PEG_molratio", "FIFTH%": "fifthcomponent_molratio",
           "log2_mass": "IL_to_nucleicacid_massratio", "log2_charge": "IL_to_nucleicacid_chargeratio", "log2_dose": "Dose_ug_nucleicacid"}[lever_c]
    for (bk, lp), g in t.groupby(["block", "lipid"]):
        if g[col].nunique() > 1: s.add(lp)
    return s

rows = []; labrows = []
main = E[(E.variant == "all") & (E.model == "adj")]
keys = main.groupby(["arm", "slack", "lever_c"]).lab.nunique().reset_index()
for _, k in keys.iterrows():
    arm, slack, lv = k.arm, k.slack, k.lever_c
    def sel(variant, model="adj", sl=slack, vifmax=10):
        x = E[(E.variant == variant) & (E.model == model) & (E.arm == arm) & (E.lever_c == lv) & ((E.slack == sl) if ":" not in lv else True)]
        return x[(x.vif.fillna(1) <= vifmax)] if model == "adj" else x
    m = lab_meta(sel("all"))
    if m is None: continue
    blocks = sel("all").block.unique()
    row = dict(arm=arm, lever=lv, slack=slack if ":" not in lv else "-", **m)
    row["n_lipids"] = len(paired_lipids(lv, blocks))
    allv = sel("all", vifmax=1e12)
    row["maxVIF"] = float(allv.vif.max()); row["n_blocks_vif_excluded"] = int(len(allv) - len(sel("all")))
    mall = lab_meta(allv); row["mu_allvif"] = mall["mu"] if mall else np.nan; row["labs_allvif"] = mall["n_labs"] if mall else 0; row["sign_allvif"] = f"{mall['labs_pos']}+/{mall['labs_neg']}-" if mall else ""
    ss = sel("all").assign(b=lambda x: x.b * x.sdx, se=lambda x: x.se * x.sdx)
    ms = lab_meta(ss); row["mu_std"] = ms["mu"] if ms else np.nan; row["ci_lo_std"] = ms["ci_lo"] if ms else np.nan; row["ci_hi_std"] = ms["ci_hi"] if ms else np.nan
    row["status"] = status(m)
    for v in ("clean", "nocaveat", "chemaxis", "no_mao"):
        mv = lab_meta(sel(v))
        row[f"mu_{v}"] = mv["mu"] if mv else np.nan; row[f"labs_{v}"] = mv["n_labs"] if mv else 0
        row[f"p_{v}"] = mv["p_hk"] if mv else np.nan
        row[f"sign_{v}"] = (f"{mv['labs_pos']}+/{mv['labs_neg']}-" if mv else "")
    for mod in ("raw", "marginal"):
        mm = lab_meta(sel("all", mod))
        row[f"mu_{mod}"] = mm["mu"] if mm else np.nan; row[f"labs_{mod}"] = mm["n_labs"] if mm else 0
    # rank-based partial rho (numeric levers)
    pr = sel("all", "partial_rho")
    if len(pr):
        ag = p3meta.aggregate(pd.DataFrame(dict(lab=pr.lab, block=pr.block, rho=pr.b, n=pr.n)))
        if ag: row.update(rho_pooled=ag["rho_pooled"], rho_labs_pos=ag["labs_pos"], rho_labs_neg=ag["labs_neg"], rho_p_re=ag["p_re"], rho_n_labs=ag["n_labs"])
    rows.append(row)
    # lab-level estimates table
    e = sel("all").dropna(subset=["b", "se"]); e = e[e.se > 0]
    ex = e.groupby(["lab", "exp"]).agg(b=("b", "mean"), se=("se", "mean"), nb=("b", "size")).reset_index()
    for _, r in ex.iterrows(): labrows.append(dict(arm=arm, lever=lv, slack=row["slack"], lab=r.lab, exp=r.exp, b=r.b, se=r.se, nb=r.nb))
M = pd.DataFrame(rows)
# BH over the family of levers with >=3 labs (by arm); declare family size
fam = M.n_labs >= 3
M["family_size"] = int(fam.sum())
M["q_bh"] = np.nan
M.loc[fam, "q_bh"] = p3meta.bh(M.loc[fam, "p_hk"].fillna(1).values)
M = M.sort_values(["arm", "n_labs", "lever"], ascending=[True, False, True])
M.to_csv(p3lib.OUT + "/d04_meta.csv", index=False)
pd.DataFrame(labrows).to_csv(p3lib.OUT + "/d04_lab_estimates.csv", index=False)

# lab-split validation: random split labs into discovery/validation halves
rng = np.random.default_rng(20261124)
LE = pd.DataFrame(labrows)
sv = []
for (arm, lv, sl), g in LE.groupby(["arm", "lever", "slack"]):
    labs = g.lab.unique()
    if len(labs) < 4: continue
    ok = tot = disc_sig = both = 0; fullsign = np.sign(lab_meta(g.assign(block=g.exp))["mu"])
    keep_sign = 0
    for _ in range(300):
        p = rng.permutation(labs); h = len(labs) // 2
        d_, v_ = p[:h], p[h:]
        md = lab_meta(g[g.lab.isin(d_)].assign(block=g.exp)); mv = lab_meta(g[g.lab.isin(v_)].assign(block=g.exp))
        if md is None or mv is None: continue
        tot += 1
        s = np.sign(md["mu"]) == np.sign(mv["mu"]); ok += int(s)
        keep_sign += int(np.sign(md["mu"]) == fullsign)
        if md.get("p_hk", 1) < 0.05:
            disc_sig += 1
            if s and mv.get("p_hk", 1) < 0.05: both += 1
    sv.append(dict(arm=arm, lever=lv, slack=sl, n_labs=len(labs), splits=tot, frac_halves_same_sign=ok / tot, frac_disc_sign_equals_full=keep_sign / tot,
                   n_disc_sig=disc_sig, n_disc_sig_and_replicate=both))
pd.DataFrame(sv).to_csv(p3lib.OUT + "/d04_split_validation.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
cols = ["arm", "lever", "slack", "n_labs", "n_exps", "n_blocks", "n_lipids", "mu", "ci_lo", "ci_hi", "p_hk", "I2", "labs_pos", "labs_neg", "loo_min", "loo_max", "mu_clean", "labs_clean", "mu_nocaveat", "mu_no_mao", "labs_no_mao", "mu_raw", "mu_marginal", "maxVIF", "status", "q_bh"]
print(M[cols].round(3).to_string())
print(pd.DataFrame(sv).round(3).to_string())
