"""Stream B shared code: independent re-implementation of the block -> lab -> RE estimand used in a01,
plus variant builders (audit-clean, caveat-dropped, chemistry-only), LOLO, lab-split, cell-class maps.

Independent code path: lipid table, Spearman, partial-rank correlation (closed-form from rank correlations),
n-weighted Fisher-z lab combination and DerSimonian-Laird are all written here, NOT imported from p3meta.
Only data loading (p3lib) and the molecule feature table (mol_features.csv.gz) are shared.
Estimand: per block, Spearman(descriptor, per-lipid mean Experiment_value) over lipids (>=15 lipids, >=3 levels);
blocks within a lab combined by (n-3)-weighted mean Fisher z; labs combined by DL random effects (each lab once).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib

OUT = p3lib.OUT
MIN_N, MIN_LEV = 15, 3
SIZE_CTRL = {"heavy": "Heavy.Atoms", "mass": "ExactMolWt", "ntails": "n_tails"}
# features that are (near-)identical to a size control and are skipped when adjusting for it
SELF_SKIP = {"Heavy.Atoms": {"heavy", "Heavy.Atoms"}, "ExactMolWt": {"ExactMolWt", "Molecular.Weight"}, "n_tails": {"n_tails"}}


def feat_names():
    ft = pd.read_csv(os.path.join(OUT, "mol_features.csv.gz"), nrows=2)
    stored = ["Rings", "Aromatic.Rings", "Rotatable.Bonds", "ExactMolWt", "Topological.Polar.Surface.Area",
              "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors", "LogP", "Molar.Refractivity", "Fraction.sp3.Carbons",
              "sp3.Carbons", "Nitrogen.Count", "has_ester", "has_carbonate", "has_disulfide", "Num_carbon_in_tail",
              "num_protonatable_nitrogens", "num_permanent_cationic_N", "formal_net_charge", "num_unsaturated_cc_bonds"]
    return list(dict.fromkeys(stored + [c for c in ft.columns if c != "IL_SMILES"]))


_FT = None
def ft():
    global _FT
    if _FT is None:
        _FT = pd.read_csv(os.path.join(OUT, "mol_features.csv.gz")).drop_duplicates("IL_SMILES")
    return _FT


def lipid_tab(d, extra_first=()):
    """one row per (block, lipid SMILES): mean Experiment_value, + stored descriptors, + RDKit feats, + meta."""
    d = d[(d.IL_SMILES != "") & d.Experiment_value.notna()]
    stored = ["Heavy.Atoms", "ExactMolWt", "Rings", "Aromatic.Rings", "Rotatable.Bonds", "Topological.Polar.Surface.Area",
              "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors", "LogP", "Molar.Refractivity", "Fraction.sp3.Carbons",
              "sp3.Carbons", "Nitrogen.Count", "has_ester", "has_carbonate", "has_disulfide", "Num_carbon_in_tail",
              "num_protonatable_nitrogens", "num_permanent_cationic_N", "formal_net_charge", "num_unsaturated_cc_bonds"]
    stored = [c for c in stored if c in d.columns]
    agg = {"value": ("Experiment_value", "mean"), "nrow": ("Experiment_value", "size"), "lab": ("lab", "first"),
           "exp": ("Experiment_ID", "first"), "IL_name": ("IL_name", "first"), "model": ("Model_type", "first"),
           "cargo": ("Cargo", "first"), "dose": ("Dose_ug_nucleicacid", "median")}
    for c in stored: agg[c] = (c, "first")
    for c in extra_first: agg[c] = (c, "first")
    t = d.groupby(["block", "IL_SMILES"], sort=False).agg(**agg).reset_index()
    f = ft()
    t = t.merge(f.rename(columns={c: c for c in f.columns if c != "IL_SMILES"}), on="IL_SMILES", how="left", suffixes=("", "_f"))
    return t


def variant_rows(d, variant):
    if variant in ("raw", "adj_heavy", "adj_mass", "adj_ntails"): return d
    if variant == "audit": return d[d.Experiment_ID.isin(p3lib.audited_clean_experiments())]
    if variant == "caveat": return d[~d.caveat]
    if variant == "chem": return d[d.design_axis == "chemistry"]
    raise ValueError(variant)


def _rank(a): return stats.rankdata(a)


def block_rho(x, y, z=None):
    m = np.isfinite(x) & np.isfinite(y)
    if z is not None: m &= np.isfinite(z)
    if m.sum() < MIN_N: return None
    x, y = x[m], y[m]
    if len(np.unique(x)) < MIN_LEV: return None
    rx, ry = _rank(x), _rank(y)
    r_xy = np.corrcoef(rx, ry)[0, 1]
    if z is None:
        return (r_xy, int(m.sum())) if np.isfinite(r_xy) else None
    z = z[m]
    if len(np.unique(z)) < MIN_LEV: return None
    rz = _rank(z)
    r_xz, r_yz = np.corrcoef(rx, rz)[0, 1], np.corrcoef(ry, rz)[0, 1]
    den = np.sqrt(max(1 - r_xz ** 2, 0) * max(1 - r_yz ** 2, 0))
    if den < 1e-6: return None
    r = (r_xy - r_xz * r_yz) / den
    return (r, int(m.sum())) if np.isfinite(r) else None


def block_table(lt, feats, ctrl=None):
    """long DataFrame: feature, block, lab, rho, n"""
    rows = []
    for bk, g in lt.groupby("block", sort=False):
        if len(g) < MIN_N: continue
        y = g.value.values.astype(float); lab = g.lab.iloc[0]
        z = g[ctrl].values.astype(float) if ctrl else None
        for f in feats:
            if ctrl and f in SELF_SKIP.get(ctrl, ()): continue
            r = block_rho(g[f].values.astype(float), y, z)
            if r: rows.append((f, bk, lab, r[0], r[1]))
    return pd.DataFrame(rows, columns=["feature", "block", "lab", "rho", "n"])


def lab_level(bt):
    """per (feature, lab): n-weighted Fisher-z, total weight, n_blocks"""
    b = bt.copy()
    b["z"] = np.arctanh(np.clip(b.rho, -0.999, 0.999)); b["w"] = (b.n - 3).clip(lower=1)
    b["zw"] = b.z * b.w
    g = b.groupby(["feature", "lab"]).agg(zw=("zw", "sum"), W=("w", "sum"), nb=("block", "size"), nl=("n", "sum")).reset_index()
    g["z"] = g.zw / g.W
    return g[["feature", "lab", "z", "W", "nb", "nl"]]


def dl(z, v):
    z = np.asarray(z, float); v = np.asarray(v, float); k = len(z)
    w = 1 / v; mu_f = (w * z).sum() / w.sum(); Q = (w * (z - mu_f) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (v + tau2); mu = (ws * z).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 and k > 1 else 0.0
    return mu, se, tau2, I2


def meta(z, W):
    k = len(z)
    if k < 2: return None
    mu, se, tau2, I2 = dl(z, 1 / np.asarray(W, float))
    p = 2 * stats.norm.sf(abs(mu / se))
    return mu, se, tau2, I2, p


def summarize(bt):
    """per-feature pooled stats (lab-level RE), matching a01 columns + CI + lab sign counts."""
    ll = lab_level(bt); rows = []
    nb = bt.groupby("feature").agg(n_blocks=("block", "size"), n_lipids=("n", "sum"), med_block=("rho", "median"))
    for f, g in ll.groupby("feature"):
        r = meta(g.z.values, g.W.values)
        if r is None: continue
        mu, se, tau2, I2, p = r
        rows.append(dict(feature=f, rho=np.tanh(mu), ci_lo=np.tanh(mu - 1.96 * se), ci_hi=np.tanh(mu + 1.96 * se), se_z=se, I2=I2,
                         p=p, n_labs=len(g), labs_pos=int((g.z > 0).sum()), labs_neg=int((g.z < 0).sum()),
                         n_blocks=int(nb.loc[f, "n_blocks"]), n_lipids=int(nb.loc[f, "n_lipids"]), med_block_rho=float(nb.loc[f, "med_block"])))
    s = pd.DataFrame(rows)
    if len(s): s["q"] = bh(s.p.values)
    return s, ll


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def lolo(ll):
    """per feature: leave-one-lab-out min/max pooled rho, and which lab drops it most toward 0"""
    rows = []
    for f, g in ll.groupby("feature"):
        if len(g) < 3: continue
        v = []
        for i in range(len(g)):
            h = g.drop(g.index[i]); r = meta(h.z.values, h.W.values)
            if r: v.append((np.tanh(r[0]), r[4], g.lab.iloc[i]))
        a = np.array([x[0] for x in v])
        rows.append(dict(feature=f, lolo_min=a.min(), lolo_max=a.max(), lolo_maxp=max(x[1] for x in v),
                         lolo_lab_of_min=v[int(a.argmin())][2], lolo_lab_of_max=v[int(a.argmax())][2]))
    return pd.DataFrame(rows)


def lab_split(ll, nsplit=1000, seed=0, q_disc=0.05, min_half=3):
    """repeated random lab split: discovery BH q<q_disc (family = features evaluable in discovery);
    validation: held-out RE p<0.05 and same sign. returns per-feature rates and overall rate."""
    rng = np.random.default_rng(seed)
    labs = sorted(ll.lab.unique()); feats = sorted(ll.feature.unique())
    G = {f: g.set_index("lab") for f, g in ll.groupby("feature")}
    hit = {f: 0 for f in feats}; val = {f: 0 for f in feats}; valsign = {f: 0 for f in feats}
    tot_hit = tot_val = tot_vs = 0; fam_sizes = []
    for s in range(nsplit):
        perm = rng.permutation(labs); disc = set(perm[: len(labs) // 2]); held = set(perm[len(labs) // 2:])
        res = {}
        for f in feats:
            g = G[f]
            dg = g[g.index.isin(disc)]; hg = g[g.index.isin(held)]
            if len(dg) < min_half or len(hg) < min_half: continue
            rd = meta(dg.z.values, dg.W.values); rh = meta(hg.z.values, hg.W.values)
            if rd is None or rh is None: continue
            res[f] = (rd, rh)
        if not res: continue
        fs = list(res); q = bh([res[f][0][4] for f in fs]); fam_sizes.append(len(fs))
        for f, qq in zip(fs, q):
            if qq < q_disc:
                rd, rh = res[f]; hit[f] += 1; tot_hit += 1
                same = np.sign(rd[0]) == np.sign(rh[0])
                if same: valsign[f] += 1; tot_vs += 1
                if same and rh[4] < 0.05: val[f] += 1; tot_val += 1
    out = pd.DataFrame(dict(feature=feats, split_hits=[hit[f] for f in feats], split_sign_keep=[valsign[f] for f in feats],
                            split_validated=[val[f] for f in feats]))
    out["frac_hit"] = out.split_hits / nsplit
    out["frac_sign_keep"] = out.split_sign_keep / out.split_hits.where(out.split_hits > 0)
    out["frac_validated"] = out.split_validated / out.split_hits.where(out.split_hits > 0)
    overall = dict(nsplit=nsplit, median_family=float(np.median(fam_sizes)) if fam_sizes else np.nan, total_hits=tot_hit,
                   frac_sign_keep=tot_vs / tot_hit if tot_hit else np.nan, frac_validated=tot_val / tot_hit if tot_hit else np.nan)
    return out, overall


# ---------------------------------------------------------------- cell classes
CELL_CLASS = {
    "HepG2": "hepatic", "mouse_hepatocyte_primary": "hepatic",
    "HeLa": "epithelial_cancer", "A549": "epithelial_cancer", "HBE": "epithelial_cancer", "BEAS-2B": "epithelial_cancer",
    "IGROV1": "epithelial_cancer", "PC3": "epithelial_cancer", "ARPE-19": "epithelial_cancer", "BeWo_b30": "epithelial_cancer",
    "HEK293T": "epithelial_cancer",
    "DC2.4": "immune", "BMDC_mouse_primary": "immune", "Jurkat": "immune", "human_T_lymphocyte_primary": "immune",
    "human_CD8_T_lymphocyte_primary": "immune", "RAW264.7": "immune", "THP-1": "immune", "Ramos": "immune",
    "C2C12": "muscle_mesenchymal", "mouse_chondrocyte_primary": "muscle_mesenchymal", "NIH-3T3": "muscle_mesenchymal",
    "HUVEC": "endothelial",
    "B16F10": "other_tumor", "MC38": "other_tumor", "4T1": "other_tumor", "Neuro2a": "other_tumor", "INS-1E": "other_tumor",
}
# per-model lists (printed in report): note HEK293T is kidney-derived epithelial-like; kept in epithelial_cancer bucket
KEY_QUANT = ["tail_total_C", "tail_max_len", "n_tails", "LogP", "Topological.Polar.Surface.Area", "n_basic_N", "tail_dbl_total",
             "n_ester", "n_hydroxyl", "min_N_ester_dist", "head_heavy", "tail_C_frac"]
