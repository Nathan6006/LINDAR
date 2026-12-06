"""Stream I common helpers (chemotype map). Own block definition (vivo block includes Model_type, as in streams C/E),
lipid x block table, within-block percentile, lab aggregation. Reads only p3lib/p3feat outputs + stream-I results."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta

R = p3lib.OUT


def rows(arm):
    d = p3lib.load(arm).copy()
    if arm == "vivo":
        d["block"] = d["block"] + "|" + d["Model_type"].where(d["Model_type"] != "", "NA")
    d["year"] = d["Experiment_ID"].str.extract(r"_(\d{4})")[0].astype(int)
    return d[d.IL_SMILES != ""].copy()


def all_rows():
    return pd.concat([rows("vitro"), rows("vivo")], ignore_index=True)


def clean_set():
    return set(p3lib.audited_clean_experiments())


def attach_families(d):
    """Add fam_a (library prefix), cl06, cl07 (Butina), class_c, head_class, tail_type to the row table."""
    pm = pd.read_csv(os.path.join(R, "i01_prefix_map.csv"), keep_default_na=False)[["Experiment_ID", "IL_name", "IL_SMILES", "fam_a"]]
    pm = pm.drop_duplicates(["Experiment_ID", "IL_name", "IL_SMILES"])
    d = d.merge(pm, on=["Experiment_ID", "IL_name", "IL_SMILES"], how="left")
    nn = pd.read_csv(os.path.join(R, "i02_nn.csv.gz"), usecols=["IL_SMILES", "cl06", "cl07"])
    cl = pd.read_csv(os.path.join(R, "i01_lipid_class.csv.gz"), usecols=["IL_SMILES", "class_c", "head_class", "tail_type"])
    d = d.merge(nn, on="IL_SMILES", how="left").merge(cl, on="IL_SMILES", how="left")
    d["cl06"] = d.cl06.astype(int).astype(str); d["cl07"] = d.cl07.astype(int).astype(str)
    return d


def lipid_block(d, chem_only=False, nocav=False, keep=("fam_a", "cl06", "cl07", "class_c")):
    """One row per (arm, block, IL_SMILES): mean Experiment_value, lab, exp, nrow; plus within-block percentile
    (mid-rank/n, ties averaged) and size-adjusted percentile residual (pct regressed on rank of Heavy.Atoms in block)."""
    x = d
    if chem_only:
        x = x[x.design_axis == "chemistry"]
    if nocav:
        x = x[~x.caveat]
    g = x.groupby(["arm", "block", "IL_SMILES"], sort=False)
    ag = dict(value=("Experiment_value", "mean"), nrow=("Experiment_value", "size"), lab=("lab", "first"),
              exp=("Experiment_ID", "first"), year=("year", "first"), celltype=("Model_type", "first"),
              target=("Model_target", "first"), heavy=("Heavy.Atoms", "first"))
    for k in keep:
        if k in x.columns:
            ag[k] = (k, "first")
    t = g.agg(**ag).reset_index()
    t = t[np.isfinite(t.value)].copy()
    t["n_blk"] = t.groupby(["arm", "block"]).value.transform("size")
    t["pct"] = (t.groupby(["arm", "block"]).value.rank(method="average") - 0.5) / t.n_blk
    t["rh"] = t.groupby(["arm", "block"]).heavy.rank(method="average")
    t["pct_adj"] = np.nan
    for k, gi in t.groupby(["arm", "block"]).groups.items():
        sub = t.loc[gi]
        if sub.heavy.nunique() < 3 or len(sub) < 5:
            t.loc[gi, "pct_adj"] = sub.pct - sub.pct.mean()
        else:
            sl = np.polyfit(sub.rh.values, sub.pct.values, 1)
            t.loc[gi, "pct_adj"] = sub.pct.values - np.polyval(sl, sub.rh.values)
    return t


def lab_combine(df, val, w):
    """df: columns lab, val, w. n-weighted mean within lab; returns lab-level DataFrame."""
    def f(g):
        ww = g[w].values.astype(float)
        return pd.Series(dict(m=np.average(g[val], weights=ww), w=ww.sum(), nb=len(g)))
    return df.groupby("lab").apply(f, include_groups=False)


def re_pool(m, v):
    """DL random effects over labs. m = lab means, v = variances. Returns mu, se, tau2, I2."""
    return p3meta.re_meta(np.asarray(m, float), np.asarray(v, float))
