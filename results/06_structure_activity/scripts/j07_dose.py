"""J07: dose structure (vitro).
 (A) GS_2025: 12 lipids x 3 doses x 3 cell lines (same formulation at every dose): per-cell rank concordance across doses, dose-response
     slope per lipid, descriptor Spearman by dose (n=12 lipids: descriptive only).
 (B) SP_2020 / LL_2013: same-recipe dose series, mean z by dose (descriptive).
 (C) Re-derivation of stream B's dose contrast on block-level slopes (j06) with MISSING doses excluded.  Stream B's b04 assigned
     dose_grp by np.where(dose<=q1,'low',np.where(dose<=q2,'mid','high')); NaN dose falls through to 'high'.  We tabulate B's 'high' group
     and the corrected groups.
 (D) within-lab dose regression: for labs with >=2 distinct KNOWN mRNA block-median doses: slope of Fisher z on log10 dose, per descriptor.
Outputs: outputs/cache/j07_gs2025.csv, j07_bdose_groups.csv, j07_dose_contrast.csv, j07_dose_withinlab.csv
Run: python3 -I results/06_structure_activity/scripts/j07_dose.py"""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import j_common as J, p3meta
d = J.vitro_rows(); d = d[~d.bound]
F = p3meta.feat_table().drop_duplicates("IL_SMILES").set_index("IL_SMILES")
# (A)
g = d[d.Experiment_ID == "GS_2025"].copy()
g["tailC"] = g.IL_SMILES.map(F.tail_total_C); g["nbN"] = g.IL_SMILES.map(F.n_basic_N); g["heavy"] = g.IL_SMILES.map(F.heavy)
g["logp"] = g.LogP; g["tpsa"] = g["Topological.Polar.Surface.Area"]
rows = []
for cell, x in g.groupby("Model_type"):
    P = x.pivot_table(index="mol", columns="Dose_ug_nucleicacid", values="Experiment_value")
    ds = sorted(P.columns)
    for a, b in itertools.combinations(ds, 2):
        rows.append(dict(kind="dose_rank_concordance", cell=cell, d1=a, d2=b, n=len(P), rho=stats.spearmanr(P[a], P[b])[0],
                         tau=stats.kendalltau(P[a], P[b])[0]))
    # saturation: per-lipid slope vs log2 dose; mean z by dose
    for dd in ds: rows.append(dict(kind="mean_z_by_dose", cell=cell, d1=dd, n=len(P), mean=P[dd].mean(), sd=P[dd].std()))
    sl = P.apply(lambda r: np.polyfit(np.log2(ds), r.values, 1)[0], axis=1)
    rows.append(dict(kind="per_lipid_slope_per_doubling", cell=cell, n=len(sl), mean=sl.mean(), sd=sl.std(), min=sl.min(), max=sl.max(),
                     frac_negative=float((sl < 0).mean())))
    meta = x.groupby("mol").agg(tailC=("tailC", "first"), nbN=("nbN", "first"), heavy=("heavy", "first"), logp=("logp", "first"), tpsa=("tpsa", "first"))
    for f in ["tailC", "nbN", "heavy", "logp", "tpsa"]:
        for dd in ds:
            v = P[dd]; m = meta.loc[v.index, f]
            rows.append(dict(kind="descr_rho_by_dose", cell=cell, feature=f, d1=dd, n=len(v), rho=stats.spearmanr(m, v)[0]))
        sl_c = stats.spearmanr(meta.loc[sl.index, f], sl)[0]
        rows.append(dict(kind="descr_vs_slope", cell=cell, feature=f, n=len(sl), rho=sl_c))
    rows.append(dict(kind="descr_range", cell=cell, n=len(meta), mean=meta.tailC.min(), sd=meta.tailC.max()))
G = pd.DataFrame(rows); G.to_csv(J.RES + "/j07_gs2025.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(G[G.kind.isin(["dose_rank_concordance", "mean_z_by_dose", "per_lipid_slope_per_doubling", "descr_range"])].round(3).to_string())
print(G[G.kind == "descr_rho_by_dose"].pivot_table(index=["feature", "cell"], columns="d1", values="rho").round(2).to_string())
# (B)
for e in ("SP_2020", "LL_2013"):
    x = d[d.Experiment_ID == e]
    print(e, x.groupby("Dose_ug_nucleicacid").Experiment_value.agg(["size", "mean", "std"]).round(2).to_dict("index"))
# (C) B's dose groups
S = pd.read_csv(J.RES + "/j06_block_slopes.csv.gz")
bm = S.drop_duplicates("block")[["block", "lab", "exp", "cell", "cls", "dose", "cargo", "n", "method"]].copy()
m = bm.cargo == "mRNA"
q1, q2 = bm.loc[m, "dose"].quantile([1 / 3, 2 / 3])
bm["B_group_reproduced"] = np.where(~m, "non_mRNA", np.where(bm.dose <= q1, "low", np.where(bm.dose <= q2, "mid", "high")))
bm["dose_missing"] = bm.dose.isna()
bm["fixed_group"] = np.where(~m, "non_mRNA", np.where(bm.dose.isna(), "dose_unknown", np.where(bm.dose <= 0.025, "low(<=0.025)", np.where(bm.dose <= 0.1, "mid(0.025-0.1]", "high(>0.1)"))))
bm.to_csv(J.RES + "/j07_bdose_groups.csv", index=False)
print("tertile cuts on >=15-lipid mRNA blocks (J's table):", q1, q2)
print(pd.crosstab(bm.B_group_reproduced, bm.dose_missing))
print(bm[bm.B_group_reproduced == "high"][["block", "lab", "dose"]].to_string())
# contrast: block-level rho for tail_total_C by group, lab-level
T = S[(S.adj == "raw")].merge(bm[["block", "B_group_reproduced", "fixed_group"]], on="block")
out = []
for f in ["tail_total_C", "n_tail_arms6", "n_basic_N", "LogP", "Heavy.Atoms"]:
    t = T[T.feature == f].copy(); t["z"] = np.arctanh(np.clip(t.rho, -.999, .999))
    for col in ("B_group_reproduced", "fixed_group"):
        for grp, x in t.groupby(col):
            lab = x.groupby("lab").z.mean()
            out.append(dict(feature=f, scheme=col, group=grp, n_blocks=len(x), n_labs=len(lab), rho=float(np.tanh(lab.mean())),
                            labs_pos=int((lab > 0).sum()), labs_neg=int((lab < 0).sum())))
C = pd.DataFrame(out); C.to_csv(J.RES + "/j07_dose_contrast.csv", index=False)
print(C[C.feature == "tail_total_C"].round(2).to_string())
# within-lab high-vs-rest, B style, both schemes (tail_total_C raw)
def wl(t, col, grp):
    r = []
    for lab, x in t.groupby("lab"):
        a = x[x[col] == grp]; b = x[x[col] != grp]
        if len(a) and len(b): r.append((lab, a.z.mean() - b.z.mean(), len(a), len(b)))
    return r
t = T[(T.feature == "tail_total_C")].copy(); t["z"] = np.arctanh(np.clip(t.rho, -.999, .999))
print("B-style within-lab high-vs-rest (tail_total_C raw) under B_group_reproduced:", [(a, round(b, 2), c, e) for a, b, c, e in wl(t, "B_group_reproduced", "high")])
t2 = t[t.fixed_group != "dose_unknown"]
print("same, fixed scheme (known-dose only; high=>0.1):", [(a, round(b, 2), c, e) for a, b, c, e in wl(t2, "fixed_group", "high(>0.1)")])
print("fixed scheme low vs rest:", [(a, round(b, 2), c, e) for a, b, c, e in wl(t2, "fixed_group", "low(<=0.025)")])
# (D) within-lab dose regression
R = []
for f in ["tail_total_C", "n_tail_arms6", "n_basic_N", "LogP", "Heavy.Atoms", "Topological.Polar.Surface.Area"]:
    t = S[(S.adj == "raw") & (S.feature == f) & (S.cargo == "mRNA") & S.dose.notna()].copy(); t["z"] = np.arctanh(np.clip(t.rho, -.999, .999)); t["ld"] = np.log10(t.dose)
    for lab, x in t.groupby("lab"):
        if x.ld.nunique() >= 2:
            sl = np.polyfit(x.ld, x.z, 1)[0] if len(x) > 1 else np.nan
            R.append(dict(feature=f, lab=lab, n_blocks=len(x), n_doses=x.ld.nunique(), dose_range=f"{x.dose.min():.3g}-{x.dose.max():.3g}", slope_z_per_decade=sl,
                          exps=";".join(x.exp), cells=";".join(sorted(set(x.cell)))))
W = pd.DataFrame(R); W.to_csv(J.RES + "/j07_dose_withinlab.csv", index=False)
print(W.round(2).to_string())
