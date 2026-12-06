"""POST-HOC VARIANT (not part of the frozen verdicts): molecular rules re-estimated WITHIN library family
(IL_name prefix before the first '_'), i.e. x and y demeaned by family inside each block, families with >=2 lipids only.
Asks: is the rule a within-series SAR or a between-series difference? Same aggregation (lab RE, HKSJ). Output outputs/cache/n03_withinseries.csv"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import n_core as C, p3lib
RES = p3lib.OUT
S = pd.read_csv(os.path.join(RES, "n01_summary.csv"))
sgn = S.drop_duplicates("rule").set_index("rule").s.to_dict()
rows = []
CL = pd.read_csv(os.path.join(RES, "e00_clusters.csv.gz"))
for scheme in ("prefix", "cl60", "cl70"):
    for arm in ("vitro", "vivo"):
        t0 = C.lipid_tab(arm, "all").merge(CL, on="IL_SMILES", how="left")
        for rid in [r for r in C.MOL if r.startswith("N")]:
            xfun, binary = C.MOL[rid]
            t = C.scope(rid, arm, t0)
            bl = []
            for bk, g in t.groupby("eblock", sort=False):
                x = np.asarray(xfun(g), float); y = g.value.values.astype(float)
                fam = (g.il_name.astype(str).str.split("_").str[0].values if scheme == "prefix" else g[scheme].values)
                m = np.isfinite(x) & np.isfinite(y)
                d = pd.DataFrame(dict(x=x[m], y=y[m], f=fam[m]))
                d = d[d.groupby("f").x.transform("size") >= 2]
                if len(d) < 15: continue
                xd = d.x - d.groupby("f").x.transform("mean"); yd = d.y - d.groupby("f").y.transform("mean")
                if (xd.abs() > 1e-9).sum() < 10 or xd.nunique() < 3: continue
                r = stats.spearmanr(xd, yd)[0]
                if np.isfinite(r): bl.append(dict(block=bk, lab=g.lab.iloc[0], rho=r, n=len(d)))
            L = C.lab_table(pd.DataFrame(bl), "rho") if bl else pd.DataFrame(columns=["lab", "z", "v", "nb"])
            r = C.summarize(L, sgn[rid], "rho") if len(L) else dict(K=0)
            r.update(rule=rid, arm=arm, scheme=scheme, s=sgn[rid], n_blocks=len(bl)); rows.append(r)
P = pd.DataFrame(rows)
P["q"] = np.nan
for _k, g in P[(P.K >= 3) & P.p.notna()].groupby(["arm", "scheme"]):
    P.loc[g.index, "q"] = C.bh(g.p.values)
P["verdict"] = [C.verdict(r.dropna().to_dict(), r.s, r.q if np.isfinite(r.q) else 1.0, None) if r.K >= 3 else "UNTESTABLE" for _, r in P.iterrows()]
P.to_csv(os.path.join(RES, "n03_withinseries.csv"), index=False)
print(P[["rule", "arm", "scheme", "K", "mu_rho", "p", "q", "verdict"]].round(3).to_string())
