"""E09: (a) ApoE-KO vs B6 contrast within AH_2026 (the only experiment with both strains; 1 lab -> descriptive, lipid-bootstrap CI);
(b) per-experiment breakdown of the spleen-liver tropism feature associations (transparency for the <=5-lab family);
(c) which tropism axes the corpus can NOT address (charge type, helper lipid, PEG): counts of multi-organ experiments with variation."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta, e_common as ec
import e06_tropism as e6

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
d = ec.rows("vivo"); d = d[d.Experiment_ID == "AH_2026"]
t = d.groupby(["Model_type", "Model_target", "IL_SMILES"]).Experiment_value.median().unstack("Model_type").reset_index()
ft = ec.feats()
t = t.join(ft, on="IL_SMILES")
st = d.groupby("IL_SMILES")[[c for c in p3meta.stored_cols()]].first(); t = t.join(st, on="IL_SMILES", rsuffix="_s")
# (a1) strain concordance per target
rows = []
for tg, g in t.groupby("Model_target"):
    rows.append(dict(target=tg, rho_B6_vs_APOEko=stats.spearmanr(g.Mouse_B6, g.Mouse_APOEko)[0], mean_B6=g.Mouse_B6.mean(), mean_APOEko=g.Mouse_APOEko.mean(), mean_diff_z=(g.Mouse_APOEko - g.Mouse_B6).mean()))
S = pd.DataFrame(rows); S.to_csv(os.path.join(ec.RES, "e09_strain_concordance.csv"), index=False); print(S.round(3).to_string()); print("median rho B6~APOEko", S.rho_B6_vs_APOEko.median())
# (a2) feature associations by strain, averaged over 16 targets, with lipid bootstrap CI of the strain difference
FE = ec.feature_list(); rng = np.random.default_rng(2); out = []
lipids = t.IL_SMILES.unique(); piv = {tg: g.set_index("IL_SMILES") for tg, g in t.groupby("Model_target")}
def mean_rho(sel, f, strain):
    rs = []
    for tg, g in piv.items():
        gg = g.loc[g.index.intersection(sel)]
        x = gg[f].values.astype(float); y = gg[strain].values
        if np.ptp(x) == 0: continue
        rs.append(stats.spearmanr(x, y)[0])
    return np.mean(rs)
for f in FE:
    if f not in t.columns: continue
    a, b = mean_rho(lipids, f, "Mouse_B6"), mean_rho(lipids, f, "Mouse_APOEko")
    bs = []
    for _ in range(200):
        sel = pd.Index(rng.choice(lipids, len(lipids)))   # lipid bootstrap (duplicates collapse via index intersection -> approximate)
        bs.append(mean_rho(sel.unique(), f, "Mouse_APOEko") - mean_rho(sel.unique(), f, "Mouse_B6"))
    out.append(dict(feature=f, rho_B6=a, rho_APOEko=b, diff=b - a, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
A = pd.DataFrame(out); A["excl0"] = (A.lo > 0) | (A.hi < 0); A.to_csv(os.path.join(ec.RES, "e09_strain_feature_diff.csv"), index=False)
print(A.sort_values("diff", key=abs, ascending=False).head(12).round(3).to_string(index=False)); print("features with CI excl 0:", int(A.excl0.sum()), "of", len(A))
# (b) per-experiment breakdown spleen-liver
o = e6.lipid_organ_table(); J = e6.contrasts(o, "spleen", "liver")
rows = []
for (e, m), g in J.groupby(["Experiment_ID", "Model_type"]):
    if len(g) < 12: continue
    for f in FE:
        if f not in g.columns: continue
        r = p3meta.rho_block(g[f].values.astype(float), g.pctdiff.values, 12)
        if r: rows.append(dict(exp=e, model=m, lab=g.lab.iloc[0], n=r[1], feature=f, rho=r[0]))
Wd = pd.DataFrame(rows).pivot_table(index="feature", columns=["exp", "model"], values="rho"); Wd.to_csv(os.path.join(ec.RES, "e09_spleen_liver_by_experiment.csv"))
print(Wd.loc[["n_tail_arms6", "tail_min_len", "head_heavy", "spacer_total_C", "n_basic_N", "num_protonatable_nitrogens", "tail_total_C", "heavy", "LogP", "n_ester", "n_hydroxyl", "n_amide"]].round(2).to_string())
# (c) multi-organ experiments with formulation / charge variation
dd = ec.rows("vivo"); dd = dd[dd.Route_of_administration == "intravenous"]
g = dd.groupby("Experiment_ID").agg(targets=("Model_target", "nunique"), lipids=("IL_SMILES", "nunique"), HL=("HL_name", "nunique"), PEG=("PEG_name", "nunique"), perm_cat=("num_permanent_cationic_N", lambda s: int((s > 0).sum())),
                                  ilratio=("IL_molratio", "nunique"), lab=("lab", "first"))
g = g[g.targets >= 2]; g.to_csv(os.path.join(ec.RES, "e09_multiorgan_design_inventory.csv")); print(g)
