"""I04: dark-matter map. Re-derived on the live corpus.
 (1) nearest-neighbour Tanimoto (count ECFP4) from each lipid to the closest lipid measured by a DIFFERENT lab (i02_nn);
 (2) coverage: fraction of lipids / Butina clusters / PCA-grid cells / head-class x tail-type cells whose neighbourhood is
     measured by >=1, >=2, >=3 labs;
 (3) where within-block top performers (percentile >=0.9; block >=20 lipids) sit relative to cross-lab-explored space.
Outputs outputs/cache/i04_*.csv|json, outputs/cache/i04_pca_coords.csv.gz (PC1, PC2 per lipid)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
import i_common as C, p3meta
RDLogger.DisableLog("rdApp.*")
OUT = {}
d = C.attach_families(C.all_rows())
nn = pd.read_csv(os.path.join(C.R, "i02_nn.csv.gz"))
cls = pd.read_csv(os.path.join(C.R, "i01_lipid_class.csv.gz"))
L = nn.merge(cls, on="IL_SMILES")
arm_of = d.groupby("IL_SMILES").arm.agg(lambda s: "both" if s.nunique() > 1 else s.iloc[0])
lab1 = d.groupby("IL_SMILES").lab.agg(lambda s: sorted(set(s))[0])
L["arm"] = L.IL_SMILES.map(arm_of); L["lab1"] = L.IL_SMILES.map(lab1)
refset = set(d[d.IL_name.str.lower().str.contains(r"mc3|sm-?102|alc-?0315|c12-?200|ckk-?e12|kc2|l319", regex=True)].IL_SMILES)
L["is_ref"] = L.IL_SMILES.isin(refset)
OUT["n_lipids"] = len(L); OUT["n_lipids_ge2labs_exact"] = int((L.labs_self >= 2).sum()); OUT["n_ref_lipids"] = int(L.is_ref.sum())

# ---- (1) nearest cross-lab neighbour ----
def nnstats(x, tag):
    q = x.nn_cross.dropna()
    r = dict(tag=tag, n=len(x), n_no_other_lab_lipid=int(x.nn_cross.isna().sum()), median=q.median(), q10=q.quantile(.1), q25=q.quantile(.25), q75=q.quantile(.75), q90=q.quantile(.9))
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        r[f"frac_ge_{t}"] = float((x.nn_cross >= t - 1e-6).mean())
    # strict version: an exact lipid measured by a 2nd lab counts as sim 1.0 (it IS cross-lab explored)
    xs = np.where(x.labs_self >= 2, 1.0, x.nn_cross.fillna(0))
    for t in (0.5, 0.6, 0.7, 0.8):
        r[f"frac_ge_{t}_incl_exact"] = float((xs >= t - 1e-6).mean())
    return r
rows = [nnstats(L, "all lipids"), nnstats(L[~L.is_ref], "excl. reference lipids"), nnstats(L[L.arm == "vitro"], "vitro-only lipids"),
        nnstats(L[L.arm == "vivo"], "vivo-only lipids"), nnstats(L[L.arm == "both"], "lipids in both arms")]
# per-lab: lipids from the lab (any row), nearest neighbour measured by a different lab than ANY of lipid's labs is what nn_cross is;
# per-lab view uses lab1 (first lab) -- lipids with >1 lab are the few reference lipids
for lab, g in L.groupby("lab1"):
    if len(g) >= 20:
        rows.append(nnstats(g, "lab:" + lab))
pd.DataFrame(rows).to_csv(os.path.join(C.R, "i04_nn_cross_summary.csv"), index=False)
pd.DataFrame(np.histogram(L.nn_cross.dropna(), bins=np.arange(0, 1.0001, 0.05))).T.rename(columns={0: "count", 1: "edge"}).to_csv(os.path.join(C.R, "i04_nn_cross_hist.csv"), index=False)

# ---- (2) coverage ----
cov = []
for arm in ("all", "vitro", "vivo"):
    for t in (50, 60, 70, 80):
        col = f"nlab_{arm}_{t}"
        x = L[L[col] > 0]
        cov.append(dict(scope=arm, tau=t / 100, n_lipids=len(x), frac_ge1=float((x[col] >= 1).mean()), frac_ge2=float((x[col] >= 2).mean()), frac_ge3=float((x[col] >= 3).mean()),
                        frac_ge5=float((x[col] >= 5).mean())))
pd.DataFrame(cov).to_csv(os.path.join(C.R, "i04_coverage_lipids.csv"), index=False)
# cluster-level coverage: labs measuring any member
labs_of = d.groupby("IL_SMILES").lab.agg(lambda s: set(s))
for cc in ("cl06", "cl07"):
    L["_l"] = L.IL_SMILES.map(labs_of)
    g = L.groupby(cc)._l.agg(lambda s: len(set().union(*s)))
    sz = L.groupby(cc).size()
    OUT[f"{cc}_n_clusters"] = int(len(g))
    for k in (1, 2, 3, 5):
        OUT[f"{cc}_frac_clusters_ge{k}labs"] = float((g >= k).mean())
        OUT[f"{cc}_frac_lipids_in_clusters_ge{k}labs"] = float((L[cc].map(g) >= k).mean())
    # size-restricted: clusters with >=5 lipids
    big = sz[sz >= 5].index
    OUT[f"{cc}_n_clusters_ge5members"] = int(len(big))
    for k in (2, 3):
        OUT[f"{cc}_frac_clusters_ge5members_ge{k}labs"] = float((g[big] >= k).mean())
    L[cc + "_nlabs"] = L[cc].map(g)

# PCA map on count ECFP4
gen = G.GetMorganGenerator(radius=2, fpSize=2048)
X = np.zeros((len(L), 2048), dtype=np.float32)
for i, s in enumerate(L.IL_SMILES):
    fp = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)); X[i] = np.log1p(fp)
svd = TruncatedSVD(n_components=5, random_state=0).fit(X)
Z = svd.transform(X); del X
OUT["pca_explained_var_ratio"] = [float(v) for v in svd.explained_variance_ratio_]
L["pc1"], L["pc2"], L["pc3"] = Z[:, 0], Z[:, 1], Z[:, 2]
heavy = d.groupby("IL_SMILES")["Heavy.Atoms"].first()
OUT["pc1_vs_heavyatoms_spearman"] = float(stats.spearmanr(L.pc1, L.IL_SMILES.map(heavy))[0])
OUT["pc2_vs_heavyatoms_spearman"] = float(stats.spearmanr(L.pc2, L.IL_SMILES.map(heavy))[0])
L[["IL_SMILES", "pc1", "pc2", "pc3", "labs_self", "nn_cross", "cl06", "cl07", "class_c", "head_class", "tail_type", "arm", "lab1", "is_ref"]].to_csv(
    os.path.join(C.R, "i04_pca_coords.csv.gz"), index=False, compression="gzip", float_format="%.4f")
# grid coverage: 30x30 grid over PC1xPC2 (cells = occupied bins; lab set = union of labs of member lipids)
NB = 30
gx = pd.cut(L.pc1, NB, labels=False); gy = pd.cut(L.pc2, NB, labels=False)
L["gcell"] = gx.astype(str) + "_" + gy.astype(str)
gl = L.groupby("gcell")._l.agg(lambda s: len(set().union(*s)))
gn = L.groupby("gcell").size()
OUT["grid_NB"] = NB; OUT["grid_cells_total"] = NB * NB; OUT["grid_cells_occupied"] = int(len(gl))
for k in (1, 2, 3, 5):
    OUT[f"grid_frac_occupied_cells_ge{k}labs"] = float((gl >= k).mean())
    OUT[f"grid_frac_lipids_in_cells_ge{k}labs"] = float((L.gcell.map(gl) >= k).mean())
big = gn[gn >= 10].index
OUT["grid_cells_ge10lipids"] = int(len(big))
for k in (2, 3):
    OUT[f"grid_frac_cells_ge10lipids_ge{k}labs"] = float((gl[big] >= k).mean())
L["grid_nlabs"] = L.gcell.map(gl)
for nb_ in (10, 20, 60, 100):
    gcc = pd.cut(L.pc1, nb_, labels=False).astype(str) + "_" + pd.cut(L.pc2, nb_, labels=False).astype(str)
    gg = L.groupby(gcc)._l.agg(lambda s: len(set().union(*s)))
    OUT[f"grid{nb_}_cells_occupied"] = int(len(gg)); OUT[f"grid{nb_}_frac_occupied_ge2labs"] = float((gg >= 2).mean()); OUT[f"grid{nb_}_frac_occupied_ge3labs"] = float((gg >= 3).mean())
    OUT[f"grid{nb_}_frac_lipids_ge2labs"] = float((gcc.map(gg) >= 2).mean()); OUT[f"grid{nb_}_frac_lipids_ge3labs"] = float((gcc.map(gg) >= 3).mean())
# head-class x tail-type matrix
L["ht"] = L.head_class + "|" + L.tail_type
hm = L.groupby("ht").agg(n=("IL_SMILES", "size"), nlab=("_l", lambda s: len(set().union(*s))), head_class=("head_class", "first"), tail_type=("tail_type", "first")).reset_index()
hm.to_csv(os.path.join(C.R, "i04_head_tail_matrix.csv"), index=False)
OUT["ht_head_classes"] = int(L.head_class.nunique()); OUT["ht_tail_types"] = int(L.tail_type.nunique())
OUT["ht_cells_possible"] = OUT["ht_head_classes"] * OUT["ht_tail_types"]; OUT["ht_cells_occupied"] = int(len(hm))
for k in (1, 2, 3, 5):
    OUT[f"ht_frac_occupied_ge{k}labs"] = float((hm.nlab >= k).mean())
    OUT[f"ht_frac_possible_ge{k}labs"] = float((hm.nlab >= k).sum() / OUT["ht_cells_possible"])
OUT["ht_lipid_share_in_top10_cells"] = float(hm.n.nlargest(10).sum() / hm.n.sum())
# class_c coverage
cc = L.groupby("class_c").agg(n=("IL_SMILES", "size"), nlab=("_l", lambda s: len(set().union(*s))), nn_cross_median=("nn_cross", "median"),
                              frac_nn_ge07=("nn_cross", lambda s: (s >= 0.7).mean())).reset_index()
cc.to_csv(os.path.join(C.R, "i04_class_coverage.csv"), index=False)

# ---- (3) top performers vs explored space ----
lbv = {}
for var, kw in {"primary": {}, "clean": dict(clean=True), "chem": dict(chem=True), "nocav": dict(nocav=True)}.items():
    dd = d[d.Experiment_ID.isin(C.clean_set())] if kw.get("clean") else d
    lb = C.lipid_block(dd, chem_only=kw.get("chem", False), nocav=kw.get("nocav", False), keep=("cl07",))
    lb = lb.merge(L[["IL_SMILES", "nn_cross", "labs_self", "nlab_all_60", "nlab_all_70", "grid_nlabs", "cl07_nlabs", "is_ref", "pc1", "pc2"]], on="IL_SMILES", how="left")
    lb = lb[lb.n_blk >= 20]
    lbv[var] = lb
res = []
heavy_of = d.groupby("IL_SMILES")["Heavy.Atoms"].first()
for var, lb in lbv.items():
    lb = lb.assign(hv=lb.IL_SMILES.map(heavy_of))
    for arm in ("vitro", "vivo"):
        x = lb[lb.arm == arm]
        x = x.assign(top=(x.pct >= 0.9).astype(int))
        for m in ("nn_cross", "nlab_all_60", "grid_nlabs", "cl07_nlabs"):
            for adj in (False, True):
                bl = []
                for b, g in x.groupby("block"):
                    if g[m].nunique() < 3 or len(g) < 20: continue
                    if adj:
                        r = p3meta.partial_rank(g[m].values.astype(float), g.pct.values, g.hv.values.astype(float))
                        r = (r[0], r[1]) if r else None
                    else:
                        r0 = stats.spearmanr(g[m], g.pct)[0]; r = (r0, len(g)) if np.isfinite(r0) else None
                    if r: bl.append(dict(block=b, lab=g.lab.iloc[0], rho=r[0], n=r[1]))
                a = p3meta.aggregate(pd.DataFrame(bl)) if bl else None
                if a:
                    a.update(var=var, arm=arm, metric=m, size_adjusted=adj, share_top_in_ge2lab_cell=float((x[x.top == 1][m] >= (0.7 if m == "nn_cross" else 2)).mean()),
                             share_all_in_ge2lab_cell=float((x[m] >= (0.7 if m == "nn_cross" else 2)).mean()))
                    res.append(a)
pd.DataFrame(res).to_csv(os.path.join(C.R, "i04_top_vs_explored.csv"), index=False)
# top-decile lipid location: share with cross-lab neighbour >=0.7, versus the block's own lipids; lab-level
x = lbv["primary"]; tops = x[x.pct >= 0.9]
OUT["top_decile_lipidblocks"] = int(len(tops)); OUT["top_decile_unique_lipids"] = int(tops.IL_SMILES.nunique())
OUT["top_decile_nn_cross_median"] = float(tops.drop_duplicates("IL_SMILES").nn_cross.median())
OUT["all_blockedlipids_nn_cross_median"] = float(x.drop_duplicates("IL_SMILES").nn_cross.median())
# top performers by structural class: lab-level enrichment is in i03; here: where they sit on the head-tail matrix
tops_ht = tops.merge(L[["IL_SMILES", "ht"]], on="IL_SMILES").groupby("ht").agg(n_top=("IL_SMILES", "nunique"), labs=("lab", "nunique")).reset_index()
allht = x.merge(L[["IL_SMILES", "ht"]], on="IL_SMILES").groupby("ht").agg(n_all=("IL_SMILES", "nunique")).reset_index()
th = allht.merge(tops_ht, on="ht", how="left").fillna(0)
th = th.merge(hm[["ht", "nlab"]], on="ht")
th["top_rate"] = th.n_top / th.n_all
th.to_csv(os.path.join(C.R, "i04_top_by_headtail.csv"), index=False)
json.dump(OUT, open(os.path.join(C.R, "i04_summary.json"), "w"), indent=1)
print(json.dumps(OUT, indent=1))
