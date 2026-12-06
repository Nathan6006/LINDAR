"""Stream F shared code: the (block, lipid) modelling table, feature groups, leave-one-lab/experiment-out engine,
within-block metrics and lab-level aggregation.  Every f0*_ script imports this.

TARGET: within-block percentile of the per-(block, lipid) mean Experiment_value  pct = (rank-0.5)/n  (average ranks).
EVAL  : per held-out block Spearman(pred, value) and top-decile precision enrichment (precision/0.1); blocks combined within
        lab by n-weighted Fisher z (p3meta.aggregate), each held-out lab counts once.
Fixed (untuned, declared) hyper-parameters except ridge/elastic-net alpha which is chosen by inner lab-grouped CV on TRAINING labs only.
"""
import sys, os, re, warnings, functools
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")  # box is shared (load avg >100): no thread oversubscription
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta
warnings.filterwarnings("ignore")

RES = p3lib.OUT
MIN_N = 15
CLEAN = set(p3lib.audited_clean_experiments())

# ----------------------------------------------------------------------------------------------------------- features
GROUPS = {
 "size": ["heavy", "Heavy.Atoms", "ExactMolWt", "Molar.Refractivity", "Rotatable.Bonds", "sp3.Carbons"],
 "polarity": ["Topological.Polar.Surface.Area", "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors", "LogP",
              "frac_heteroatom", "o_to_n", "Fraction.sp3.Carbons"],
 "amine_head": ["Nitrogen.Count", "num_protonatable_nitrogens", "num_permanent_cationic_N", "formal_net_charge", "n_basic_N",
                "n_primary_amine", "n_secondary_amine", "n_tertiary_amine", "n_piperazine", "n_piperidine", "n_pyrrolidine",
                "n_morpholine", "n_quat", "n_guanidine", "n_aromatic_N", "n_imidazole", "mean_branching_N",
                "is_cyclic_amine_head", "ring_N_basic", "n_N_with_hydroxyethyl", "n_N_with_methyl", "min_N_N_dist",
                "head_heavy", "Rings", "Aromatic.Rings"],
 "linker": ["has_ester", "has_carbonate", "has_disulfide", "n_ester", "n_amide", "n_carbonate", "n_carbamate", "n_urea",
            "n_disulfide", "n_thioether", "n_ether", "n_acrylate_ester", "n_hydroxyl", "n_halogen", "min_N_ester_dist",
            "min_N_amide_dist", "min_N_OH_dist", "n_EWG_within3_of_N", "n_OH_within3_of_N", "basic_N_with_beta_hetero"],
 "tails": ["Num_carbon_in_tail", "n_tails", "n_tail_arms6", "tail_total_C", "tail_max_len", "tail_min_len", "tail_mean_len",
           "tail_len_sd", "tail_branch_pts", "tail_branched", "tail_C_frac", "tail_C_per_basicN", "tails_per_basicN",
           "spacer_total_C", "tail_longest_over_total"],
 "unsat": ["tail_dbl_total", "tail_unsat_frac", "num_unsaturated_cc_bonds", "n_cc_double", "n_cc_triple"],
}
CHEM_GROUPS = list(GROUPS)
CHEM = [c for g in GROUPS.values() for c in g]
RECIPE = ["HL_DOPE", "HL_DSPC", "HL_cationic", "HL_other", "peg_DMG", "peg_C14", "peg_PE", "peg_other_unk",
          "IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifth_present", "np_mass", "np_charge"]
GROUPS_RECIPE = {"recipe": RECIPE}


def family(name):
    """Library/amine code of IL_name. Tokens split on [_ - + : ( space / ' ,]; leading purely-alphabetic paper tags
    (Han, Xue, Li, plug, play, Paracyclophane...) are skipped; then >=2 leading digits -> those digits;
    else leading [digits]letters+digits (A25B7C1 -> A25, 4A3-SC8 -> 4A3, A306_C10 -> A306). Names starting '(' -> 'Rlib'."""
    nm = str(name)
    if nm.startswith("("): return "Rlib"
    toks = [x for x in re.split(r"[_\-+:(\s/',]", nm) if x]
    if not toks: return ""
    k = 0
    while k < len(toks) - 1 and re.fullmatch(r"[A-Za-z]{2,}", toks[k]) and any(ch.isdigit() for tk in toks[k + 1:] for ch in tk): k += 1
    tok = toks[k]
    m = re.match(r"^(\d{2,})(?=[A-Za-z]|$)", tok)
    if m: return m.group(1)
    m = re.match(r"^(\d*[A-Za-z]+\d+)", tok)
    return m.group(1) if m else tok


def _row_features(d, arm):
    r = pd.DataFrame(index=d.index)
    hl = d.HL_name
    r["HL_DOPE"] = (hl == "DOPE").astype(float); r["HL_DSPC"] = (hl == "DSPC").astype(float)
    r["HL_cationic"] = hl.isin(["DOTAP", "DDAB", "MDOA"]).astype(float)
    r["HL_other"] = (~hl.isin(["DOPE", "DSPC", "DOTAP", "DDAB", "MDOA"])).astype(float)
    pg = d.PEG_name
    r["peg_DMG"] = pg.str.contains("DMG|ALC-0159", regex=True).astype(float)
    r["peg_C14"] = pg.str.contains("C14", regex=False).astype(float)
    r["peg_PE"] = pg.str.contains("PE-", regex=False).astype(float)
    r["peg_other_unk"] = (1 - r[["peg_DMG", "peg_C14", "peg_PE"]].max(axis=1))
    for c in ["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio"]:
        r[c] = d[c]
    r["fifth_present"] = (d.fifthcomponent_name != "").astype(float)
    r["np_mass"] = d.IL_to_nucleicacid_massratio; r["np_charge"] = d.IL_to_nucleicacid_chargeratio
    # context (block-level conditions): cell line / target / route / cargo / process
    ctx = pd.DataFrame(index=d.index)
    for v in ["mRNA", "siRNA", "pDNA"]: ctx["cargo_" + v] = (d.Cargo == v).astype(float)
    for v in ["microfluidics", "handmixed", "automated_liquid_handler"]: ctx["mix_" + v] = (d.Mixing_method == v).astype(float)
    ctx["buf_citrate"] = d.Aqueous_buffer.str.contains("citrate", case=False).astype(float)
    ctx["buf_acetate"] = d.Aqueous_buffer.str.contains("acetate", case=False).astype(float)
    ctx["log_dose"] = np.log10(d.Dose_ug_nucleicacid.where(d.Dose_ug_nucleicacid > 0))
    if arm == "vitro":
        for v in ["HeLa", "B16F10", "DC2.4", "IGROV1", "HepG2", "A549", "C2C12", "Jurkat", "HUVEC", "HEK293T", "RAW264.7"]:
            ctx["cell_" + v] = (d.Model_type == v).astype(float)
        ctx["cell_primary"] = d.Model_type.str.contains("primary").astype(float)
    else:
        for v in ["liver", "muscle", "spleen", "lung_epithelium"]: ctx["tgt_" + v] = (d.Model_target == v).astype(float)
        for v in ["intravenous", "intramuscular"]: ctx["route_" + v] = (d.Route_of_administration == v).astype(float)
        for v in ["Mouse_B6", "Mouse_APOEko", "Mouse_BALBc"]: ctx["strain_" + v] = (d.Model_type == v).astype(float)
    return r, ctx


def cohort_filter(d, cohort):
    if cohort == "all": return d
    if cohort == "clean": return d[d.Experiment_ID.isin(CLEAN)]
    if cohort == "nocaveat": return d[~d.caveat]
    if cohort == "chem": return d[d.design_axis == "chemistry"]
    if cohort == "nodisc": return d[~d.Experiment_method.str.contains("discretized")]
    if cohort == "disc": return d[d.Experiment_method.str.contains("discretized")]
    raise ValueError(cohort)


@functools.lru_cache(maxsize=None)
def build(arm, cohort="all", min_n=MIN_N):
    """One row per (block, lipid) with blocks having >= min_n lipids. Columns: block, lab, exp, IL_SMILES, name, fam, value, pct,
    nrow, CHEM features, RECIPE (row-mean), CTX (row-mean), cl06, cl07, disc (experiment is discretized)."""
    d = cohort_filter(p3lib.load(arm), cohort)
    d = d[d.IL_SMILES != ""].copy()
    r, ctx = _row_features(d, arm)
    rc = pd.concat([d[["block", "IL_SMILES"]], r, ctx], axis=1).groupby(["block", "IL_SMILES"], sort=False).mean().reset_index()
    lt = p3meta.lipid_table(d)
    nm = d.groupby(["block", "IL_SMILES"], sort=False).agg(name=("IL_name", "first"),
                                                          disc=("Experiment_method", lambda s: float(s.str.contains("discretized").any()))).reset_index()
    t = lt.merge(rc, on=["block", "IL_SMILES"]).merge(nm, on=["block", "IL_SMILES"])
    t = t.loc[:, ~t.columns.duplicated()]
    n = t.groupby("block").value.transform("size")
    t = t[n >= min_n].copy()
    cl = pd.read_csv(os.path.join(RES, "f01_clusters.csv.gz"))[["IL_SMILES", "cl05", "cl06", "cl07"]]
    t = t.merge(cl, on="IL_SMILES", how="left")
    t["fam"] = t.lab + "::" + t.name.map(family)
    t["pct"] = t.groupby("block").value.transform(lambda s: (s.rank() - 0.5) / len(s))
    t["nblk"] = t.groupby("block").value.transform("size")
    t["w"] = 1 / np.sqrt(t.nblk)
    t = t.sort_values(["block"], kind="stable").reset_index(drop=True)
    return t


def ctx_cols(t):
    return [c for c in t.columns if re.match(r"^(cargo_|mix_|buf_|log_dose|cell_|tgt_|route_|strain_)", c)]


def feat_sets(t):
    chem = [c for c in CHEM if c in t.columns and t[c].notna().any() and t[c].nunique() > 1]
    return dict(chem=chem, recipe=[c for c in RECIPE if c in t.columns and t[c].nunique() > 1],
                ctx=[c for c in ctx_cols(t) if t[c].nunique() > 1])


# ---------------------------------------------------------------------------------------------------------- metrics
def block_metrics(y, p, frac=0.10):
    n = len(y)
    if n < MIN_N or np.std(y) == 0: return None
    k = max(1, int(np.ceil(frac * n)))
    if np.nanstd(p) == 0:                 # predictor cannot rank this block (constant): scored as no information, not dropped
        return 0.0, n, 1.0, k / n
    rho = stats.spearmanr(p, y)[0]
    top_true = set(np.argsort(-y, kind="stable")[:k])
    # ties in prediction broken by a stable random-free rule: average over tied by ranking with tiny jitter-free argsort
    pr = stats.rankdata(-p, method="average")
    sel = np.argsort(pr, kind="stable")[:k]
    prec = len(top_true & set(sel)) / k
    return rho, n, prec / (k / n), prec


def blocks_table(t, pred, label=None):
    """t rows aligned with pred; returns per-block DataFrame lab, block, exp, rho, n, enr10, prec10."""
    rows = []
    for bk, ix in t.groupby("block").indices.items():
        m = block_metrics(t.value.values[ix], np.asarray(pred)[ix])
        if m: rows.append(dict(block=bk, lab=t.lab.values[ix[0]], exp=t.exp.values[ix[0]], rho=m[0], n=m[1], enr10=m[2], prec10=m[3],
                               disc=t.disc.values[ix[0]]))
    return pd.DataFrame(rows)


def lab_table(b):
    """per-lab n-weighted Fisher z mean of block rho, mean enrichment."""
    def f(g):
        z = np.arctanh(np.clip(g.rho, -0.999, 0.999)); w = (g.n - 3).clip(lower=1)
        return pd.Series(dict(rho=float(np.tanh(np.average(z, weights=w))), enr10=float(np.average(g.enr10, weights=g.n)),
                              nb=len(g), nl=int(g.n.sum())))
    return b.groupby("lab").apply(f, include_groups=False)


def summarize(b, nboot=2000, seed=0):
    """Lab-level summary: mean lab rho (labs equal), RE pooled rho + 95% CI, lab bootstrap CI, labs positive, mean enrichment."""
    lt = lab_table(b)
    if lt.empty: return {}
    a = p3meta.aggregate(b)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(lt.rho.values, len(lt)).mean() for _ in range(nboot)]
    be = [rng.choice(lt.enr10.values, len(lt)).mean() for _ in range(nboot)]
    z = np.arctanh(a["rho_pooled"]); se = a["se_z"]
    return dict(n_labs=len(lt), n_blocks=len(b), n_lipids=int(b.n.sum()), mean_lab_rho=float(lt.rho.mean()),
                lab_boot_lo=float(np.percentile(bs, 2.5)), lab_boot_hi=float(np.percentile(bs, 97.5)),
                median_lab_rho=float(lt.rho.median()), re_rho=a["rho_pooled"], re_lo=float(np.tanh(z - 1.96 * se)) if np.isfinite(se) else np.nan,
                re_hi=float(np.tanh(z + 1.96 * se)) if np.isfinite(se) else np.nan, I2=a["I2"], labs_pos=int((lt.rho > 0).sum()),
                labs_neg=int((lt.rho < 0).sum()), mean_enr10=float(lt.enr10.mean()), enr_lo=float(np.percentile(be, 2.5)),
                enr_hi=float(np.percentile(be, 97.5)))


# ------------------------------------------------------------------------------------------------------------ models
def center(t, cols, ref=None):
    """block-centered numeric matrix (NaN -> block mean -> 0)."""
    X = t[cols].astype(float)
    m = X.groupby(t.block.values).transform("mean")
    X = X.fillna(m).fillna(0.0)
    return (X - X.groupby(t.block.values).transform("mean")).values


class Pre:
    """Linear-model preprocessor: within-block centering, missing -> block mean, scale by training sd of centred values."""
    def fit(self, t, cols):
        self.cols = cols; Xc = center(t, cols); self.sd = Xc.std(0); self.sd[self.sd == 0] = 1; return self
    def transform(self, t): return center(t, self.cols) / self.sd


def _inner_alpha(Xtr, ytr, wtr, labs, blocks, make, alphas, seed=0):
    """Inner lab-grouped CV (<=5 folds) on the TRAINING labs; metric = mean per-block Spearman."""
    ul = np.unique(labs); rng = np.random.default_rng(seed); rng.shuffle(ul)
    folds = np.array_split(ul, min(4, len(ul)))
    best, bs = alphas[0], -9
    for a in alphas:
        sc = []
        for f in folds:
            te = np.isin(labs, f); mdl = make(a).fit(Xtr[~te], ytr[~te], sample_weight=wtr[~te]); p = mdl.predict(Xtr[te])
            for bk in np.unique(blocks[te]):
                ii = np.where(te)[0][blocks[te] == bk]
                if len(ii) >= MIN_N and np.std(p[blocks[te] == bk]) > 0: sc.append(stats.spearmanr(p[blocks[te] == bk], ytr[ii])[0])
        s = np.mean(sc) if sc else -9
        if s > bs: bs, best = s, a
    return best


def fit_predict(kind, tr, te, cols, seed=0, return_model=False):
    """kind in: ridge, enet, rf, hgb, pair, hgb_c (hgb on raw + block-centred features). Returns predictions for te rows."""
    from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    y = tr.pct.values; w = tr.w.values
    if kind in ("ridge", "enet"):
        pre = Pre().fit(tr, cols); Xtr = pre.transform(tr); Xte = pre.transform(te)
        if kind == "ridge":
            make = lambda a: Ridge(alpha=a); alphas = [10, 100, 1000, 10000, 100000]
        else:
            make = lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=1000, tol=1e-2); alphas = [1e-3, 1e-2]
        a = _inner_alpha(Xtr, y, w, tr.lab.values, tr.block.values, make, alphas)
        m = make(a).fit(Xtr, y, sample_weight=w)
        out = m.predict(Xte)
        if return_model: return out, dict(kind=kind, model=m, pre=pre, alpha=a, coef=dict(zip(cols, m.coef_)))
        return out
    if kind == "pair":
        pre = Pre().fit(tr, cols); Xtr = pre.transform(tr); Xte = pre.transform(te)
        rng = np.random.default_rng(seed); I = []; J = []
        for bk, ix in tr.groupby("block").indices.items():
            k = min(len(ix) * 6, 4000)
            a = rng.choice(ix, k); b = rng.choice(ix, k); m = np.abs(y[a] - y[b]) > 0.15
            I.append(a[m]); J.append(b[m])
        I = np.concatenate(I); J = np.concatenate(J)
        D = Xtr[I] - Xtr[J]; lab = (y[I] > y[J]).astype(int); sw = np.sqrt(w[I] * w[J])
        flip = rng.random(len(lab)) < 0.5
        D[flip] *= -1; lab[flip] = 1 - lab[flip]
        m = LogisticRegression(C=0.01, fit_intercept=False, max_iter=300).fit(D, lab, sample_weight=sw)
        out = Xte @ m.coef_[0]
        if return_model: return out, dict(kind=kind, pre=pre, coef=dict(zip(cols, m.coef_[0])), w=m.coef_[0])
        return out
    if kind in ("rf", "hgb", "hgb_c"):
        Xtr = tr[cols].astype(float).values; Xte = te[cols].astype(float).values
        if kind == "hgb_c":
            Xtr = np.hstack([Xtr, center(tr, cols)]); Xte = np.hstack([Xte, center(te, cols)])
        if kind == "rf":
            m = RandomForestRegressor(n_estimators=150, min_samples_leaf=30, max_features=0.33, max_samples=0.4, n_jobs=1, random_state=seed)
            m.fit(np.nan_to_num(Xtr, nan=-1), y, sample_weight=w)  # sklearn 1.6 RF handles NaN, but -1 sentinel keeps it explicit
            out = m.predict(np.nan_to_num(Xte, nan=-1))
        else:
            m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=100, l2_regularization=1.0,
                                              random_state=seed)
            m.fit(Xtr, y, sample_weight=w); out = m.predict(Xte)
        if return_model: return out, dict(kind=kind, model=m)
        return out
    raise ValueError(kind)


def predict_with(mm, te, cols, kind=None, tr=None):
    k = mm["kind"]
    if k in ("ridge", "enet"): return mm["model"].predict(mm["pre"].transform(te))
    if k == "pair": return mm["pre"].transform(te) @ mm["w"]
    X = te[cols].astype(float).values
    if k == "hgb_c": X = np.hstack([X, center(te, cols)])
    if k == "rf": return mm["model"].predict(np.nan_to_num(X, nan=-1))
    return mm["model"].predict(X)


def baseline_predictions(tr, te, feats, kind="fixed"):
    """Single-feature rankers. sign learned on training labs (lab-level mean block Spearman of the feature vs value).
    kind='fixed' -> dict feat->pred ; kind='best' -> best |rho| feature among feats."""
    sc = {}
    for f in feats:
        bl = []
        for bk, ix in tr.groupby("block").indices.items():
            x = tr[f].values[ix].astype(float); yv = tr.value.values[ix]
            m = np.isfinite(x)
            if m.sum() >= MIN_N and np.unique(x[m]).size > 2:
                bl.append(dict(lab=tr.lab.values[ix[0]], rho=stats.spearmanr(x[m], yv[m])[0], n=m.sum()))
        if bl:
            b = pd.DataFrame(bl); b["z"] = np.arctanh(np.clip(b.rho, -.999, .999)); b["w"] = (b.n - 3).clip(lower=1)
            sc[f] = b.groupby("lab").apply(lambda g: np.average(g.z, weights=g.w), include_groups=False).mean()
    return sc


def fold_groups(t, scheme):
    return t.lab.values if scheme == "lolo" else t.exp.values


def train_mask(t, test_idx, scheme, drop_cluster=None, drop_identical=True):
    """Training rows for a fold. scheme: lolo (other labs) | loeo (other experiments, same lab allowed).
    drop_cluster in (None,'cl06','cl07'): also drop training rows whose Butina cluster contains any test lipid."""
    te = t.iloc[test_idx]
    if scheme == "lolo": m = (t.lab != te.lab.iloc[0]).values
    else: m = (t.exp != te.exp.iloc[0]).values
    if drop_identical or drop_cluster:
        m &= ~t.IL_SMILES.isin(set(te.IL_SMILES)).values
    if drop_cluster:
        m &= ~t[drop_cluster].isin(set(te[drop_cluster])).values
    return m


BEST = {}


def _fold(args):
    gid, = args
    te_idx = np.where(G_[1] == gid)[0]
    t, kinds, scheme, drop_cluster, drop_identical, extra_fn = G_[0]
    m = train_mask(t, te_idx, scheme, drop_cluster, drop_identical)
    if m.sum() < 500: return gid, te_idx, None, []
    tr = t[m]; te = t.iloc[te_idx]
    xtra = {}
    if extra_fn is not None: tr, te, xtra = extra_fn(tr, te)
    out = {}; best = []
    for name, (kind, cols) in kinds.items():
        if kind == "bestsingle":
            sc = baseline_predictions(tr, te, list(cols)); f = max(sc, key=lambda k: abs(sc[k])); sg = np.sign(sc[f]) or 1
            p = sg * te[f].astype(float).fillna(te[f].astype(float).median()).values
            best.append((name, gid, f, float(sc[f])))
        elif kind.startswith("base:"):
            f = kind.split(":")[1]; sc = baseline_predictions(tr, te, [f]); sg = np.sign(sc.get(f, 0)) or 1
            p = sg * te[f].astype(float).fillna(te[f].astype(float).median()).values
        else:
            p = fit_predict(kind, tr, te, list(cols) + [c for g in name.split("+")[1:] for c in xtra.get(g, [])])
        out[name] = p
    return gid, te_idx, out, best


G_ = None


def run_cv(t, kinds, featsets=None, scheme="lolo", drop_cluster=None, drop_identical=True, extra_fn=None, verbose=False, nproc=int(os.environ.get("P3_NPROC", "4"))):
    """Run each (name -> (kind, cols)) in `kinds` over all folds (folds in parallel, fork). Returns dict name -> per-block metrics
    DataFrame and pooled prediction vectors (aligned with t). `extra_fn(tr, te)` may return (tr, te, cols_extra) to append features;
    it returns (tr, te, {group: [new cols]}); a model named 'x+te+lab' gets the 'te' and 'lab' column groups appended."""
    global G_
    preds = {k: np.full(len(t), np.nan) for k in kinds}
    g = fold_groups(t, scheme)
    G_ = ((t, kinds, scheme, drop_cluster, drop_identical, extra_fn), g)
    from multiprocessing import get_context
    ctx = get_context("fork")
    with ctx.Pool(nproc) as p:
        res = p.map(_fold, [(gid,) for gid in pd.unique(g)], chunksize=1)
    for gid, te_idx, out, best in res:
        if out is None: continue
        for name, p_ in out.items(): preds[name][te_idx] = p_
        for name, gg, f, v in best: BEST.setdefault(name, []).append((gg, f, v))
        if verbose: print("fold", gid, len(te_idx), flush=True)
    out = {}
    for name in kinds:
        ok = ~np.isnan(preds[name])
        out[name] = blocks_table(t[ok].reset_index(drop=True), preds[name][ok])
    return out, preds


def te_extra(keys=("fam", "cl05", "cl06", "cl07")):
    """extra_fn factory: leave-block-out target encoding of mean pct per key (training rows exclude their own block) + lab one-hots."""
    def fn(tr, te):
        tr = tr.copy(); te = te.copy(); new = []
        for k in keys:
            g = tr.groupby(k).pct.agg(["sum", "count"]); gb = tr.groupby([k, "block"]).pct.agg(["sum", "count"])
            s_all = tr[k].map(g["sum"]).values; c_all = tr[k].map(g["count"]).values
            sb = gb["sum"].reindex(pd.MultiIndex.from_arrays([tr[k], tr.block])).values; cb = gb["count"].reindex(pd.MultiIndex.from_arrays([tr[k], tr.block])).values
            den = c_all - cb
            tr["te_" + k] = np.where(den > 0, (s_all - sb) / np.where(den > 0, den, 1), np.nan); tr["ten_" + k] = np.where(den > 0, den, 0)
            ct = te[k].map(g["count"]).fillna(0).values
            te["te_" + k] = np.where(ct > 0, te[k].map(g["sum"]).fillna(0).values / np.where(ct > 0, ct, 1), np.nan); te["ten_" + k] = ct
            new += ["te_" + k, "ten_" + k]
        labcols = []
        for l in sorted(tr.lab.unique()):
            c = "lab_" + l
            tr[c] = (tr.lab == l).astype(float); te[c] = (te.lab == l).astype(float); labcols.append(c)
        return tr, te, {"te": new, "lab": labcols}
    return fn
