"""J08: readout compression (discretised luminescence) and cargo, vitro.
 (A) In-silico: for each CONTINUOUS block (method luminescence_normalized, >=100 lipids, tie_share<0.05) coarsen its lipid values into the level
     proportions observed in each DISCRETISED block (rank-based assignment of ordinal levels; ties in the value broken by average rank), and recompute
     descriptor Spearman.  attenuation = rho_disc/rho_cont per descriptor; summarised as pooled slope of rho_disc on rho_cont (through origin) over blocks x
     descriptors with |rho_cont|>=0.05, per observed discretised template (n levels, modal share).
 (B) Observed: block-level slopes (j06) in discretised vs continuous blocks: lab-aggregated mean |rho| and mean rho by descriptor; within-lab pairs.
 (C) Cargo: Anderson DG HeLa blocks, siRNA (AA_2008,KW_2014,KL_2010) vs mRNA (BL_2023b,BL_2024,LM_2019): lab-internal contrast per descriptor, with both cargos on the same cell line.
Outputs outputs/cache/j08_insilico.csv, j08_observed.csv, j08_cargo.csv"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import j_common as J, p3lib, p3meta
rng = np.random.default_rng(7)
S = pd.read_csv(J.RES + "/j06_block_slopes.csv.gz")
DESC = ["n_basic_N", "tail_total_C", "n_tail_arms6", "LogP", "Topological.Polar.Surface.Area", "head_heavy", "Heavy.Atoms", "n_ester"]
d = p3lib.load("vitro"); d = d[(d.IL_SMILES != "") & np.isfinite(d.Experiment_value) & ~d.value_is_bound.isin(["upper", "lower"])]
lt = p3meta.lipid_table(d)
# templates: observed level proportions of each discretised block (lipid-level values)
tmpl = {}
for b, g in lt.groupby("block"):
    if len(g) >= 100:
        meta = d[d.block == b].Experiment_method.iloc[0]
        if "discretized" in meta:
            vals, cnt = np.unique(np.round(g.value.values, 9), return_counts=True)
            if len(vals) <= 12: tmpl[b] = cnt / cnt.sum()
print("discretised templates:", {b: (len(p), round(p.max(), 2)) for b, p in tmpl.items()})
cont = [b for b, g in lt.groupby("block") if len(g) >= 100 and "discretized" not in d[d.block == b].Experiment_method.iloc[0]
        and S[S.block == b].tie_share.max() < 0.05]
print("continuous blocks used:", len(cont))
rows = []
for tb, p in tmpl.items():
    cuts = np.cumsum(p)[:-1]
    for cb in cont:
        g = lt[lt.block == cb]; y = g.value.values
        # ordinal levels by rank quantile (ties in y broken by average rank)
        q = (stats.rankdata(y) - 0.5) / len(y)
        lev = np.searchsorted(cuts, q, side="right")
        for f in DESC:
            x = g[f].values.astype(float); m = np.isfinite(x)
            if m.sum() < 30 or len(np.unique(x[m])) < 3: continue
            r0 = stats.spearmanr(x[m], y[m])[0]; r1 = stats.spearmanr(x[m], lev[m])[0] if len(np.unique(lev[m])) > 1 else np.nan
            rows.append(dict(template=tb, n_levels=len(p), modal_share=p.max(), cont_block=cb, lab=g.lab.iloc[0], feature=f, rho_cont=r0, rho_disc=r1))
I = pd.DataFrame(rows); I.to_csv(J.RES + "/j08_insilico.csv", index=False)
J2 = I[I.rho_cont.abs() >= 0.05].copy()
def thru0(x, y): return float((x * y).sum() / (x * x).sum())
sumr = []
for (t, nl, ms), x in J2.groupby(["template", "n_levels", "modal_share"]):
    sumr.append(dict(template=t, n_levels=nl, modal_share=ms, n_pairs=len(x), slope_through_0=thru0(x.rho_cont.values, x.rho_disc.values),
                     median_ratio=float(np.median(x.rho_disc / x.rho_cont))))
SR = pd.DataFrame(sumr); SR.to_csv(J.RES + "/j08_insilico_summary.csv", index=False)
print(SR.round(3).to_string())
print("in-silico overall slope through 0:", round(thru0(J2.rho_cont.values, J2.rho_disc.values), 3), "n", len(J2), "blocks", J2.cont_block.nunique())
# (B) observed
O = S[S.adj == "raw"].copy(); O["disc"] = O.method.str.contains("discretized")
O["z"] = np.arctanh(np.clip(O.rho, -.999, .999))
res = []
for f in DESC + ["tail_dbl_total", "n_hydroxyl"]:
    x = O[O.feature == f]
    for disc, g in x.groupby("disc"):
        lab = g.groupby("lab").agg(z=("z", "mean"), az=("z", lambda s: s.abs().mean()))
        res.append(dict(feature=f, discretised=disc, n_blocks=len(g), n_labs=len(lab), rho=float(np.tanh(lab.z.mean())), mean_abs_z=float(lab.az.mean()),
                        labs_pos=int((lab.z > 0).sum()), labs_neg=int((lab.z < 0).sum())))
Ob = pd.DataFrame(res); Ob.to_csv(J.RES + "/j08_observed.csv", index=False)
print(Ob.round(3).to_string())
# within-lab pairs: labs with both
W = []
for f in DESC:
    x = O[O.feature == f]
    for lab, g in x.groupby("lab"):
        a, b = g[g.disc], g[~g.disc]
        if len(a) and len(b): W.append(dict(feature=f, lab=lab, n_disc=len(a), n_cont=len(b), z_disc=a.z.mean(), z_cont=b.z.mean(), diff=a.z.mean() - b.z.mean()))
W = pd.DataFrame(W); W.to_csv(J.RES + "/j08_withinlab_disc.csv", index=False)
print(W.round(2).to_string())
# (C) cargo
C = []
for f in DESC + ["tail_dbl_total", "n_hydroxyl", "min_N_ester_dist"]:
    x = S[(S.adj == "raw") & (S.feature == f) & (S.lab == "Anderson DG") & (S.cell == "HeLa")]
    if x.empty: continue
    sir = x[x.cargo == "siRNA"]; mr = x[x.cargo == "mRNA"]
    if len(sir) and len(mr):
        C.append(dict(feature=f, n_sirna=len(sir), n_mrna=len(mr), sirna_blocks=";".join(sir.exp), mrna_blocks=";".join(mr.exp), rho_sirna=sir.rho.mean(), rho_mrna=mr.rho.mean(),
                      diff=sir.rho.mean() - mr.rho.mean(), min_sirna=sir.rho.min(), max_sirna=sir.rho.max(), min_mrna=mr.rho.min(), max_mrna=mr.rho.max()))
C = pd.DataFrame(C); C.to_csv(J.RES + "/j08_cargo.csv", index=False)
print(C.round(2).to_string())
