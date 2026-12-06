"""B05: within-series vs between-series effects.  Groupings (per block):
  prefix   : library prefix of IL_name (text before the first '_'; names with no '_' are singletons and drop out)
  butina60 : Butina clusters (rdkit.ML.Cluster.Butina) on COUNT ECFP4 (r=2, 2048, Tanimoto on counts), similarity cutoff 0.6 (distance 0.4)
  butina70 : same, similarity cutoff 0.7 (distance 0.3)   [never Bemis-Murcko: these lipids are mostly acyclic]
Clusters are computed per block over that block's lipids (so no global 20k x 20k matrix).
Groups kept: >=3 lipids in the block, and (for 'within') descriptor not constant in the group; whole-block groups dropped.
 within  : Spearman( x - group mean(x), y - group mean(y) ) over lipids in kept groups (>=15 lipids)
 between : Spearman( group mean x, group mean y ) over kept groups (>=10 groups)
 total_sub : ordinary Spearman on the SAME lipids as 'within' (so within vs total is like-for-like)
Aggregated block -> lab -> RE as everywhere.  Outputs: outputs/cache/b05all_within_between.csv, b05all_group_coverage.csv
Run: python3 -I results/06_structure_activity/scripts/b05all_within_between_family.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, p3lib, b_common as bc
from scipy import stats
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
RDLogger.DisableLog("rdApp.*")

A = pd.read_csv(os.path.join(bc.OUT, "b02_atlas_vitro.csv"))
A2 = pd.read_csv(os.path.join(bc.OUT, "b02_atlas_vivo.csv"))
feats = list(dict.fromkeys(A[(A.p < 0.05) & A.is_rep.fillna(True)].feature.tolist() + A2[(A2.p < 0.1) & A2.is_rep.fillna(True)].feature.tolist() + bc.KEY_QUANT))
feats = [f for f in A.feature.tolist() if f in set(bc.feat_names())]   # ALL atlas descriptors
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_fp = {}
def fp(smi):
    if smi not in _fp: _fp[smi] = gen.GetCountFingerprint(Chem.MolFromSmiles(smi))
    return _fp[smi]
_cl = {}
def butina(smiles, cuts=(0.4, 0.3)):
    key = hash(tuple(smiles))
    if key in _cl: return _cl[key]
    fps = [fp(s) for s in smiles]; n = len(fps); dist = []
    for i in range(1, n):
        dist.extend((1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))).tolist())
    out = {}
    for c in cuts:
        cs = Butina.ClusterData(dist, n, c, isDistData=True)
        lab = np.empty(n, int)
        for ci, mem in enumerate(cs):
            lab[list(mem)] = ci
        out[c] = lab
    _cl[key] = out; return out


def prefix(nm):
    return nm.split("_")[0] if "_" in nm else None


def within_between(g, grp, f, min_grp=3, min_lip=15, min_groups=10):
    x = g[f].values.astype(float); y = g.value.values.astype(float)
    m = np.isfinite(x); dfx = pd.DataFrame(dict(x=x[m], y=y[m], g=grp[m]))
    dfx = dfx[dfx.g.notna()]
    sz = dfx.groupby("g").x.transform("size"); dfx = dfx[sz >= min_grp]
    if dfx.g.nunique() < 2: return None            # whole-block single group
    sdx = dfx.groupby("g").x.transform("std"); dfx = dfx[sdx > 0]
    res = {}
    if len(dfx) >= min_lip and dfx.g.nunique() >= 2:
        xc = dfx.x - dfx.groupby("g").x.transform("mean"); yc = dfx.y - dfx.groupby("g").y.transform("mean")
        if len(np.unique(xc)) >= 3:
            r = stats.spearmanr(xc, yc)[0]; rt = stats.spearmanr(dfx.x, dfx.y)[0]
            if np.isfinite(r):
                res["within"] = (r, len(dfx)); res["total_sub"] = (rt, len(dfx))
                res["sdratio"] = (float(xc.std() / dfx.x.std()), len(dfx))   # within-group SD of x relative to total SD (range restriction diagnostic)
    gm = dfx.groupby("g").agg(x=("x", "mean"), y=("y", "mean"))
    if len(gm) >= min_groups and len(np.unique(gm.x)) >= 3:
        r = stats.spearmanr(gm.x, gm.y)[0]
        if np.isfinite(r): res["between"] = (r, len(gm))
    return res


rows, cover = [], []
for arm in ("vitro", "vivo"):
    lt = bc.lipid_tab(p3lib.load(arm))
    # merge/dedupe, one table per block
    for bk, g in lt.groupby("block", sort=False):
        if len(g) < bc.MIN_N: continue
        g = g.reset_index(drop=True); lab = g.lab.iloc[0]
        groupings = {"prefix": g.IL_name.map(prefix).values}
        bu = butina(g.IL_SMILES.tolist())
        groupings["butina60"] = pd.Series(bu[0.4]).values
        groupings["butina70"] = pd.Series(bu[0.3]).values
        for gname, grp in groupings.items():
            s = pd.Series(grp); grp = s.values
            sizes = s.map(s.value_counts()) if s.notna().any() else s
            kept = s.notna() & (sizes >= 3)
            cover.append(dict(arm=arm, block=bk, lab=lab, grouping=gname, n_lipids=len(g), n_groups=int(s.nunique()), n_in_groups_ge3=int(kept.sum()),
                              n_groups_ge3=int(s[kept].nunique()), median_group_size=float(s.value_counts().median()) if s.notna().any() else np.nan))
            for f in feats:
                r = within_between(g, grp, f)
                if not r: continue
                for comp, (rho, n) in r.items(): rows.append(dict(arm=arm, grouping=gname, feature=f, comp=comp, block=bk, lab=lab, rho=rho, n=n))
    print(arm, "done", flush=True)
R = pd.DataFrame(rows)
SD = R[R.comp == "sdratio"].groupby(["arm", "grouping", "feature"]).agg(mean_sd_ratio=("rho", "mean"), median_sd_ratio=("rho", "median"), n_blocks=("rho", "size")).reset_index()
SD.to_csv(os.path.join(bc.OUT, "b05all_sdratio.csv"), index=False)
R = R[R.comp != "sdratio"]; pd.DataFrame(cover).to_csv(os.path.join(bc.OUT, "b05all_group_coverage.csv"), index=False)
R.to_csv(os.path.join(bc.OUT, "b05all_blocklevel.csv.gz"), index=False, compression="gzip")
out = []
for (arm, gn, comp), sub in R.groupby(["arm", "grouping", "comp"]):
    s, _ = bc.summarize(sub[["feature", "block", "lab", "rho", "n"]])
    s["arm"] = arm; s["grouping"] = gn; s["comp"] = comp; out.append(s)
O = pd.concat(out); O.to_csv(os.path.join(bc.OUT, "b05all_within_between.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for arm in ("vitro", "vivo"):
    for gn in ("prefix", "butina60", "butina70"):
        w = O[(O.arm == arm) & (O.grouping == gn)].pivot(index="feature", columns="comp", values="rho")
        nl = O[(O.arm == arm) & (O.grouping == gn)].pivot(index="feature", columns="comp", values="n_labs")
        w.columns = [c for c in w.columns]; print(arm, gn); print(pd.concat([w.round(3), nl.add_prefix("nlab_")], axis=1).to_string())
