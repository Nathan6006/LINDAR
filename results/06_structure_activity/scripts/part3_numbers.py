"""Live-number tables for the structure-activity results: outputs/part3_numbers.csv and outputs/part3_numbers.md.

Reads the tables written by run_part3.py in outputs/cache/ (and outputs/headline_values.csv for the headline rows) and the
corpus in data/.  Every number in the output is read from those files or computed from them here; none is typed in this script.
Sections: 0 census, the headline keys grouped by topic, size itself, lab-split definitions, scorecard grade counts, the
morpholine-versus-basicity head-swap analysis, extended atlas / matched-pair / contrast / rule evidence, the ROBUST-bar checks
(criteria i, ii, iii for the amine count, iv, v; vi, an independent verification, is not re-run) and the within-series (stream U) estimates.
Columns: section, item, quantity, value, support (labs / pairs behind the value), note.
usage: python3 -I results/06_structure_activity/scripts/part3_numbers.py   (after run_part3.py has filled outputs/cache/)
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); FOLDER = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(FOLDER))
sys.path.insert(0, HERE)
NEW = os.path.join(FOLDER, "outputs", "cache") + "/"
DATA = os.path.join(ROOT, "data")
OUT = []          # (section, item, quantity, value, support, note)


def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def f3(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return "n/a"
    if isinstance(x, (int, np.integer)): return f"{int(x):,}"
    if isinstance(x, (float, np.floating)): return f"{x:+.3f}" if abs(x) < 50 else f"{x:,.0f}"
    return str(x)
def add(sec, item, qty, new, sn="", note=""): OUT.append((sec, item, qty, f3(new), sn, note))
def rd(base, f): return pd.read_csv(base + f, low_memory=False)
def row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items(): m &= (np.abs(df[k].astype(float) - v) < 1e-9) if isinstance(v, float) else (df[k] == v).values
    assert m.sum() == 1, (kw, int(m.sum()))
    return df[m].iloc[0]
def sup(r, k="n_labs", p="labs_pos", n="labs_neg"):
    return f"{int(r[k])} labs, {int(r[p])}+/{int(r[n])}-"

# ------------------------------------------------------------------ 0. pins + census
pins = {"vitro md5": md5(os.path.join(DATA, "data_vitro.csv")), "vivo md5": md5(os.path.join(DATA, "data_vivo.csv"))}
def census(d):
    out = {}; labs = set()
    for arm in ("vitro", "vivo"):
        x = pd.read_csv(os.path.join(d, f"data_{arm}.csv"), dtype=str, keep_default_na=False, usecols=["Experiment_ID", "lab", "IL_SMILES"])
        out[arm] = dict(rows=len(x), experiments=x.Experiment_ID.nunique(), labs=x.lab.nunique(), lipids=x[x.IL_SMILES != ""].IL_SMILES.nunique()); labs |= set(x.lab)
    out["union_labs"] = len(labs); out["total_rows"] = out["vitro"]["rows"] + out["vivo"]["rows"]; return out
cn = census(DATA)
for arm in ("vitro", "vivo"):
    for k in ("rows", "experiments", "labs", "lipids"): add("0 census", arm, k, cn[arm][k])
add("0 census", "both", "total rows", cn["total_rows"]); add("0 census", "both", "distinct lab values in the union of both CSVs", cn["union_labs"])
# lab dominance: share of the (block, lipid) cells (g_common.lipid_blocks) by lab
import g_common as GC
for arm in ("vitro", "vivo"):
    lt = GC.lipid_blocks(arm, "all"); s = lt.groupby("lab").size().sort_values(ascending=False); s = s / s.sum()
    add("0 census", arm, "lab share of (block,lipid) cells, top 3 (g_common.lipid_blocks 'all')", "; ".join(f"{k} {v:.0%}" for k, v in s.head(3).items()), f"{lt.lab.nunique()} labs, {len(lt):,} cells")

# ------------------------------------------------------------------ 1. headline rows (outputs/headline_values.csv) mapped to topics
HV = pd.read_csv(os.path.join(FOLDER, "outputs", "headline_values.csv"))
COUNT_RE = __import__("re").compile(r"^(n_|k_|labs|pubs|studies|pairs|publications|blocks|exps|pos$|neg$|k$|K$)")
MAP = [("A1/A2 noise, ceiling, lab-split", ["C05", "L01", "B05", "F01"]), ("A3 overlap, power", ["I01", "I02", "D03"]), ("A4 persistence", ["G04"]),
       ("A5 vitro-vivo", ["E01", "E05"]),
       ("B1 amine count", ["B01"]), ("B2 morpholine", ["Q01", "C01", "O02", "N02"]), ("B3 size floor", ["B02", "B03", "G01", "G02", "G03", "F03", "F05", "C03"]),
       ("B4 3-4 tails", ["R01", "N01", "F04"]), ("B5 N-methyl", ["F02"]), ("B6 basicity, aromatics", ["H01", "H02", "O01", "P01"]), ("B7 PEG", ["D01"]),
       ("C1 DOPE/DSPC", ["D02"]), ("C2 amide->ester", ["C02"]), ("C3 polyamine", ["N03"]), ("C4 liver tail carbon", ["E02"]), ("C5 spleen/liver head size", ["M02", "E04"]),
       ("C9 ApoE-KO", ["E06"]), ("other", ["B04", "C04", "D02", "E03", "J01", "L02", "L03", "M01", "R02", "O01"])]
seen = set()
for sec, ids in MAP:
    for i in ids:
        if i in seen and sec == "other": continue
        seen.add(i)
        for k in HV[HV.id == i].itertuples():
            if pd.isna(k.value): add(sec, i, k.key, "NOT EXTRACTED"); continue
            c = bool(COUNT_RE.match(k.key))
            add(sec, i, k.key, int(round(k.value)) if c else float(k.value), note="COUNT" if c else "")

# ------------------------------------------------------------------ 1c. size itself (atlas within-block rho of Heavy.Atoms and mass), lab-split definitions, scorecard counts
At_n = rd(NEW, "b02_atlas_vitro.csv").set_index("feature")
for f, lab in (("heavy", "Heavy.Atoms ('heavy' in the atlas)"), ("ExactMolWt", "mass (ExactMolWt, the atlas's mass descriptor; the average Molecular.Weight is not an atlas feature)")):
    b = At_n.loc[f]
    add("1c size itself", f"{lab}: within-block rho, all labs [95% HKSJ CI]", "rho", f"{b.rho:+.3f} [{b.ci_lo:+.3f},{b.ci_hi:+.3f}]",
        f"{int(b.n_labs)} labs, {int(b.labs_pos)}+/{int(b.labs_neg)}-", f"I2 {b.I2:.2f}; LOLO range {b.lolo_min:+.3f}..{b.lolo_max:+.3f}; size adjustment not applicable (blank)")
    add("1c size itself", f"{lab}: audit-clean cohort", "rho (p)", f"{b.rho_audit:+.3f} (p={b.p_audit:.1e})", f"{int(b.nlabs_audit)} labs", "atlas stores rho and p for cohorts, not the CI")
    add("1c size itself", f"{lab}: caveat-dropped cohort", "rho (p)", f"{b.rho_caveat:+.3f} (p={b.p_caveat:.1e})", f"{int(b.nlabs_caveat)} labs", "atlas stores rho and p for cohorts, not the CI")
Lb_n = rd(NEW, "b01_labsplit_overall.csv")
for arm, var in (("vitro", "raw"), ("vitro", "adj_heavy"), ("vivo", "raw"), ("vivo", "adj_heavy")):
    b = row(Lb_n, arm=arm, variant=var)
    add("1c B05 lab-split (b_common.lab_split; b01_labsplit_overall.csv)", f"{arm} {var}: of discovery hits, share validated / share sign kept", "frac_validated / frac_sign_keep",
        f"{b.frac_validated:.3f} / {b.frac_sign_keep:.3f}", f"{int(b.total_hits)} hits, family {b.median_family:.0f}",
        "1000 random half/half lab splits; hit = BH q<0.05 over the atlas features in the discovery half; validated = same sign and held-out RE p<0.05; variant adj_heavy = atlas features size-adjusted for Heavy.Atoms")
N2_n = rd(NEW, "n02_labsplit_summary.csv")
for arm, adj in (("vitro", "raw"), ("vitro", "A1"), ("vivo", "raw"), ("vivo", "A1")):
    b = row(N2_n, arm=arm, adj=adj)
    add("1c scorecard lab-split (n02_labsplit_and_placebos.py; n02_labsplit_summary.csv)", f"{arm} {adj}: of discovery hits, share sign kept / share replicated (p<0.05, same sign)", "frac_hits_sign_kept / frac_hits_replicated_p05",
        f"{b.frac_hits_sign_kept:.3f} / {b.frac_hits_replicated_p05:.3f}", f"{int(b.n_labs)} labs, {int(b.n_rules)} rules",
        "500 random half/half lab splits over the scorecard rules; hit = discovery RE p<0.05 (no multiplicity correction)")
S_new = rd(NEW, "n04_scorecard.csv")
ctl = {"C1", "P1", "P2", "P3"}
SEC = "1c scorecard grade counts (n04_scorecard.csv, literature rules only; controls C1/P1-P3 excluded; 42 rows = 41 rules with N39 scored as N39a and N39b)"
R_ = S_new[~S_new.rule.isin(ctl)]; cnt = (len(R_), R_.grade.value_counts())
for g in ("CONFIRMED", "SUPPORTED_NOADJ", "RAW_ONLY", "WEAK", "WEAK_OPPOSITE", "UNSUPPORTED", "UNTESTABLE"):
    add(SEC, f"grade {g}", "rules", int(cnt[1].get(g, 0)), f"of {cnt[0]}",
        "CONFIRMED = raw SUPPORTED, size-adjusted (A1) SUPPORTED or WEAK, and audit-clean cohort same sign (n04_build_report.py)" if g == "CONFIRMED" else "")

# ------------------------------------------------------------------ 1d morpholine vs basicity (v4_h3.py, v4_h4.py)
SEC = "1d morpholine vs basicity (v4_h3.py, v4_h4.py; R2 variants recomputed here from v4_h3_classes.csv)"
def _v4(base):
    S = pd.read_csv(os.path.join(base, "v4_h3_classes.csv")); G = S.iloc[:len(S) // 2]
    assert np.allclose(S.iloc[len(S) // 2:].dz.values, -G.dz.values), "v4_h3_classes.csv is not [classes, reversed classes]"
    M = pd.read_csv(os.path.join(base, "v4_h4_morph_analog.csv")); P = M[M.type == "piperidine"]
    lab = P.groupby("lab").agg(dz=("dz", "mean"), dpk=("dpk", "mean"))
    nm_ = G[G.m_dir == 0]; na = nm_[nm_.a_dir == 0]
    r2 = lambda d: float(np.corrcoef(d.dz, d.dpk)[0, 1] ** 2); sl = lambda d: float((d.dpk * d.dz).sum() / (d.dpk ** 2).sum())
    g = nm_.groupby(["hA", "hB"]).agg(dz=("dz", "mean"), dpk=("dpk", "mean"), labs=("lab", "nunique")).reset_index()
    return dict(dz=lab.dz.mean(), npos=int((lab.dz > 0).sum()), nneg=int((lab.dz < 0).sum()), nlab=len(lab), npairs=P[["morph", "analog"]].drop_duplicates().shape[0], dpk=lab.dpk.mean(),
                slope_all=sl(nm_), slope_na=sl(na), r2_nm=r2(nm_), n_nm=len(nm_), r2_na=r2(na), n_na=len(na), r2_5=r2(nm_[nm_.n >= 5]), r2_5na=r2(na[na.n >= 5]), r2_2lab=r2(g[g.labs >= 2]), n_2lab=int((g.labs >= 2).sum()))
vn = _v4(NEW)
add(SEC, "direct morpholine minus piperidine, mean of lab means (same scaffold, same block)", "dz (z units)", f"{vn['dz']:+.3f}", f"{vn['nlab']} labs, {vn['npos']}+/{vn['nneg']}-, {vn['npairs']} head pairs", "pKa table inputs/h5_basicity_columns.csv.gz is precomputed and not extended to new structures")
add(SEC, "mean consensus dpK of those pairs", "dpK", f"{vn['dpk']:+.2f}", "")
add(SEC, "slope of dz on dpK, non-morpholine classes excluding aromatic/aniline changes (through the origin)", "z per pK unit", f"{vn['slope_na']:.3f}", f"{vn['n_na']} classes", "all non-morpholine classes: " + f"{vn['slope_all']:.3f}")
add(SEC, "predicted morpholine-minus-piperidine dz = slope (excl. aromatic) x mean dpK", "dz", f"{vn['slope_na'] * vn['dpk']:+.3f}", "")
for key, lab_ in (("r2_nm", "R2 class-level dz~dpK, non-morpholine classes"), ("r2_na", "R2 same, excluding aromatic/aniline changes"), ("r2_5", "R2 non-morpholine classes with >=5 pairs"), ("r2_5na", "R2 same, excluding aromatic changes"), ("r2_2lab", "R2 head-pair means over labs, >=2 labs")):
    n_ = {"r2_nm": "n_nm", "r2_na": "n_na", "r2_2lab": "n_2lab"}.get(key)
    add(SEC, lab_, "R2", f"{vn[key]:.3f}", f"{vn[n_]} classes" if n_ else "")

# ------------------------------------------------------------------ 2. extended evidence not in the headline keys
A_new = rd(NEW, "b02_atlas_vitro.csv")
for f in ("n_basic_N", "tail_total_C", "LogP", "Rotatable.Bonds", "n_tail_arms6", "n_ester", "Topological.Polar.Surface.Area"):
    b = row(A_new, feature=f); sec = "B1 amine count" if f == "n_basic_N" else "B3 size floor"
    add(sec, "atlas " + f, "within-block rho [CI]", f"{b.rho:+.3f} [{b.ci_lo:+.3f},{b.ci_hi:+.3f}]", sup(b), f"I2 {b.I2:.2f}")
    add(sec, "atlas " + f, "size-adjusted (heavy atoms) rho, p, labs", f"{b.rho_adj_heavy:+.3f} p={b.p_adj_heavy:.3f}", f"{int(b.nlabs_adj_heavy)} labs")
    add(sec, "atlas " + f, "audit-clean rho, p, labs", f"{b.rho_audit:+.3f} p={b.p_audit:.3g}", f"{int(b.nlabs_audit)} labs")
    add(sec, "atlas " + f, "caveat-dropped rho, p, labs", f"{b.rho_caveat:+.3f} p={b.p_caveat:.3g}", f"{int(b.nlabs_caveat)} labs")
    add(sec, "atlas " + f, "leave-one-lab-out range", f"{b.lolo_min:+.3f}..{b.lolo_max:+.3f}", note=f"atlas status {b.status_final}")
Q_new = rd(NEW, "q04_classpair_re.csv")
for coh in ("all", "clean", "nocaveat", "chem"):
    b = row(Q_new[(Q_new.cls_lo == "NMe2") & (Q_new.cls_hi == "morpholine") & (Q_new.arm == "vitro")], cohort=coh)
    add("B2 morpholine", f"swap NMe2->morpholine [{coh}]", "est z [HK CI]", f"{b.est:+.3f} [{b.lo:+.3f},{b.hi:+.3f}]",
        f"{int(b.n_labs)} labs, {int(b.labs_pos)}+/{int(b.labs_neg)}-, {int(b.n_sc)} scaffolds, {int(b.n_exp)} exps",
        f"I2 {b.I2:.2f}; LOO {b.loo_min:+.2f}..{b.loo_max:+.2f}")
C_new = rd(NEW, "r04d_contrasts.csv")
for coh, est in (("all", "E0_raw"), ("all", "E1_size"), ("all", "E5_cl60FE_size"), ("clean", "E1_size"), ("nocav", "E1_size")):
    for ct in ("3v2", "4v2"):
        b = row(C_new[(C_new.arm == "vitro") & (C_new.cohort == coh) & (C_new.contrast == ct)], estimator=est)
        add("B4 3-4 tails", f"{ct} [{coh}, {est}]", "rho [CI]", f"{b.rho:+.3f} [{b.lo:+.3f},{b.hi:+.3f}]", f"{int(b.K)} labs, {int(b.pos)}+/{int(b.neg)}-", f"LOLO {b.lolo_min:+.3f}..{b.lolo_max:+.3f}")
g4 = pd.read_csv(NEW + "f04_ntails3.csv"); r3 = g4[g4.rule == "n_tails>=3"].iloc[0]
add("B4 3-4 tails", "F04 rule n_tails>=3 (scored directly by f04_ntails3_gapfill.py, validated on the on-grid n_tails>=4 row)", "size-adjusted lift [bootstrap CI]", f"{r3.lift_adj:.3f} [{r3.lo_adj:.3f},{r3.hi_adj:.3f}]",
    f"{int(r3.labs_ev)} labs evaluable, {int(r3.labs_gt1_adj)}>1/{int(r3.labs_lt1_adj)}<1", f"raw lift {r3.lift:.3f}; sign-test p {r3.p_sign:.3f}")
G_new = rd(NEW, "g01_rules_vitro.csv")
g3 = pd.read_csv(NEW + "g03_rb22.csv"); rb = g3[(g3.feature == "Rotatable.Bonds") & (np.abs(g3.t - 22) < 1e-9)].iloc[0]
add("B3 size floor", "G03 Rotatable.Bonds >= 22 (scored directly by g03_rb22_gapfill.py; on-grid rows reproduce)", "top-10% log OR", rb.lor_all, f"{int(rb.k_all)} labs, {int(rb.pos_all)}+/{int(rb.neg_all)}-", "rule grid quantile is 21 on this corpus")
for f, tn in (("hydrophobic_C_nohet", 25.0), ("LogP", 9.49)):
    b = row(G_new[(G_new.outcome == "top10") & (G_new.feature == f)], t=tn)
    add("B3 size floor", f"G rule {f} >= t (t {tn})", "top-10% log OR", b.lor_all, f"{int(b.k_all)} labs, {int(b.pos_all)}+/{int(b.neg_all)}-", "")
S_new = rd(NEW, "n04_scorecard.csv")
for rule, sec in (("N06", "B4 3-4 tails"), ("N17", "C3 polyamine"), ("N18", "C3 polyamine"), ("N20", "B2 morpholine")):
    b = row(S_new, rule=rule)
    add(sec, f"scorecard {rule}: {b.statement[:48]}", "vitro est [CI] / verdict", f"{b.vitro_est} {b.vitro_verdict}", f"K={int(b.vitro_K)}",
        f"size-adj {b.vitro_A1_est} {b.vitro_A1_verdict}; grade {b.grade}")
W_new = rd(NEW, "n03_withinseries.csv")
for rule, sec in (("N06", "B4 3-4 tails"), ("N17", "C3 polyamine"), ("N18", "C3 polyamine"), ("N20", "B2 morpholine")):
    for sch in ("cl60", "cl70"):
        b = row(W_new[(W_new.rule == rule) & (W_new.arm == "vitro")], scheme=sch)
        add(sec, f"within-series {rule} Butina {sch[2:]}", "rho [CI] / verdict", f"{b.mu_rho:+.3f} [{b.lo_rho:+.3f},{b.hi_rho:+.3f}] {b.verdict}", f"K={int(b.K)}, {int(b.labs_pos)}+/{int(b.labs_neg)}-")

# within-series for the amine count (criterion iii): b05all_within_between_family.py output (all atlas descriptors; identical to the n_basic_N rows of b05)
Bn = rd(NEW, "b05all_within_between.csv")
B05_PASS = {}
for arm in ("vitro", "vivo"):
    for grp in ("butina60", "butina70"):
        b = row(Bn[(Bn.feature == "n_basic_N") & (Bn.arm == arm) & (Bn.grouping == grp)], comp="within")
        add("B1 amine count", f"within-series n_basic_N [{arm}, {grp}] (b05)", "rho [CI]", f"{b.rho:+.3f} [{b.ci_lo:+.3f},{b.ci_hi:+.3f}]",
            f"{int(b.n_labs)} labs, {int(b.labs_pos)}+/{int(b.labs_neg)}-", f"q {b.q:.3f}; I2 {b.I2:.2f}")
        if arm == "vitro": B05_PASS[grp] = bool(b.ci_lo > 0 and b.rho > 0)
        if arm == "vitro":
            tb = row(Bn[(Bn.feature == "n_basic_N") & (Bn.arm == arm) & (Bn.grouping == grp)], comp="total_sub")
            add("B1 amine count", f"fraction of the like-for-like total kept within series [{grp}]", "within / total_sub rho", f"{b.rho / tb.rho:.2f}")

# ------------------------------------------------------------------ 3. ROBUST-bar checks on the live numbers (criteria i, ii, iv, v; iii for the amine count; vi is NOT re-run)
def crit(name, K, pos, neg, lo, hi, adjp, adjrho, aud, cav, lomin, lomax, sign):
    n = pos + neg; share = max(pos, neg) / n if n else 0
    c = {"i  >=8 labs": K >= 8, "i  >=70% labs same sign": share >= 0.70, "i  CI excludes 0": (lo > 0 or hi < 0),
         "ii size-adjusted same sign, p<0.05": (adjrho * sign > 0 and adjp < 0.05),
         "iv audit-clean same sign": aud * sign > 0, "iv caveat-dropped same sign": cav * sign > 0, "v  LOLO range same sign": (lomin * sign > 0 and lomax * sign > 0)}
    for k, v in c.items(): add("A2 bar (ROBUST) on the live numbers", name, k, "PASS" if v else "FAIL")
    for g, v in B05_PASS.items(): c[f"iii within-series CI excludes 0 ({g})"] = v; add("A2 bar (ROBUST) on the live numbers", name, f"iii within-series CI excludes 0 ({g})", "PASS" if v else "FAIL", note="b05all_within_between_family.py")
    add("A2 bar (ROBUST) on the live numbers", name, "vi independent verifier", "NOT RE-RUN", note="a manual verification, not part of this code")
    return all(c.values())
b = row(A_new, feature="n_basic_N")
robust_b1 = crit("B1 amine count", b.n_labs, b.labs_pos, b.labs_neg, b.ci_lo, b.ci_hi, b.p_adj_heavy, b.rho_adj_heavy, b.rho_audit, b.rho_caveat, b.lolo_min, b.lolo_max, 1)
# the atlas's OWN status label (continuous-feature rho, size-adjusted p, audit/caveat/chem survival, LOLO); only labels REPLICATES/ROBUST/SUGGESTIVE are listed.
# NOTE: this is the atlas quantity (e.g. continuous n_tails), NOT the B-rule quantity (e.g. B4 = real-tail 3-vs-2 contrast); do not read an atlas label as a B-rule grade.
A_new_i = A_new.set_index("feature")
KEEP = {"REPLICATES", "ROBUST", "SUGGESTIVE"}
add("A2 bar (ROBUST) on the live numbers", "atlas status_final labels", "features in atlas", len(A_new_i), "features in atlas",
    "; ".join(f"{k} {int(v)}" for k, v in A_new_i.status_final.value_counts().items() if k in KEEP))
for f in sorted(A_new_i.index):
    nw = A_new_i.status_final.get(f)
    if nw not in KEEP: continue
    r = A_new_i.loc[f]
    add("A2 bar (ROBUST) on the live numbers", "atlas label (atlas quantity, not a report grade)", f, nw, note=f"size-adj {r.rho_adj_heavy:+.3f} p={r.p_adj_heavy:.3f}; surv_audit {r.surv_audit}, surv_caveat {r.surv_caveat}; {int(r.labs_pos)}+/{int(r.labs_neg)}-")
# B4's graded quantity is the real-tail 3-vs-2 contrast: criterion iv on it, from r04d (clean and no-caveat cohorts, size-adjusted E1)
for coh in ("clean", "nocav"):
    b = row(C_new[(C_new.arm == "vitro") & (C_new.cohort == coh) & (C_new.contrast == "3v2")], estimator="E1_size")
    add("A2 bar (ROBUST) on the live numbers", "B4 3-vs-2 size-adjusted (r04d E1_size)", f"iv {coh}: CI excludes 0", "PASS" if (b.lo > 0 or b.hi < 0) else "FAIL", f"K={int(b.K)}, {int(b.pos)}+/{int(b.neg)}-", note=f"{b.rho:+.3f} [{b.lo:+.3f},{b.hi:+.3f}]")

# within-series atlas (u01-u03): within-series estimates for the amine count and the morpholine count
if os.path.exists(NEW + "u03_agg.csv"):
    Un = rd(NEW, "u03_agg.csv")
    for feat, defn, kind, adj, sec in (("n_morpholine", "headcore", "beta", "none", "B2 morpholine"), ("n_morpholine", "bu60", "rho", "none", "B2 morpholine"), ("n_morpholine", "bu60", "rho", "size", "B2 morpholine"),
                                       ("n_basic_N", "bu60", "rho", "none", "B1 amine count"), ("n_basic_N", "bu60", "rho", "size", "B1 amine count"), ("n_basic_N", "bu60", "beta", "none", "B1 amine count"), ("n_basic_N", "bu70", "rho", "none", "B1 amine count")):
        sel = lambda D: row(D[(D.arm == "vitro") & (D.variant == "all") & (D.defn == defn) & (D.adj == adj) & (D.feature == feat)], kind=kind)
        b = sel(Un)
        add(sec, f"stream U within-series {feat} [{defn}, adj={adj}, {kind}]", "est [CI]", f"{b.est:+.3f} [{b.lo:+.3f},{b.hi:+.3f}]",
            f"{int(b.n_labs)} labs, {int(b.labs_pos)}+/{int(b.labs_neg)}-, {int(b.n_series)} series", f"q {b.q:.3f}; I2 {b.I2:.2f}")

# B2 per-lab view of the morpholine swap and the caveat status of the one lab that is positive
LO_new = rd(NEW, "q04_labobs_vitro_all.csv")
LO_new = LO_new[(LO_new.cls_lo == "NMe2") & (LO_new.cls_hi == "morpholine")].set_index("lab")
for lab in sorted(LO_new.index):
    b = LO_new.loc[lab]
    add("B2 morpholine", f"per-lab swap estimate: {lab}", "est z", b.est, f"{int(b.n_sc)} scaffolds, {int(b.n_exp)} exps")
# leave-one-lab-out of the all-cohort estimate: DL + HKSJ re-implementation (reproduces q04's own all-cohort row; asserted)
from scipy import stats as _st
def _re_hk(z, v):
    z = np.asarray(z, float); v = np.asarray(v, float); K = len(z); w = 1 / v; mu0 = (w * z).sum() / w.sum(); Q = (w * (z - mu0) ** 2).sum()
    tau2 = max(0, (Q - (K - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); I2 = max(0, (Q - (K - 1)) / Q) if Q > 0 else 0
    ws = 1 / (v + tau2); mu = (ws * z).sum() / ws.sum(); q = (ws * (z - mu) ** 2).sum() / (K - 1); se = np.sqrt(max(1, q) / ws.sum()); t = _st.t.ppf(.975, K - 1)
    return mu, mu - t * se, mu + t * se, I2
_qa = Q_new[(Q_new.cls_lo == "NMe2") & (Q_new.cls_hi == "morpholine") & (Q_new.arm == "vitro") & (Q_new.cohort == "all")].iloc[0]
_mu, _lo, _hi, _I2 = _re_hk(LO_new.est.values, LO_new["var"].values)
assert abs(_mu - _qa.est) < 5e-4 and abs(_lo - _qa.lo) < 5e-4 and abs(_I2 - _qa.I2) < 5e-3, "re-implementation does not reproduce q04 all-cohort row"
for lab in sorted(LO_new.index):
    y = LO_new[LO_new.index != lab]; m2, l2, h2, i2 = _re_hk(y.est.values, y["var"].values)
    add("B2 morpholine", f"all cohort without lab {lab}", "est z [HK CI], I2", f"{m2:+.3f} [{l2:+.3f},{h2:+.3f}] I2 {i2:.2f}", f"{len(y)} labs", f"with all {len(LO_new)} labs: {_mu:+.3f} [{_lo:+.3f},{_hi:+.3f}] I2 {_I2:.2f} (reproduces q04)")
NC = Q_new[(Q_new.cls_lo == "NMe2") & (Q_new.cls_hi == "morpholine") & (Q_new.arm == "vitro")].set_index("cohort")
for coh in ("all", "chem", "nocaveat", "clean"):
    add("B2 morpholine", f"labs in cohort {coh}", "lab list", NC.loc[coh].labs)

df = pd.DataFrame(OUT, columns=["section", "item", "quantity", "value", "support", "note"])
df.to_csv(os.path.join(FOLDER, "outputs", "part3_numbers.csv"), index=False)
L = ["# Structure-activity numbers on the corpus in data/ (GENERATED by `scripts/part3_numbers.py`; do not edit)", "",
     "Inputs: tables in `outputs/cache/` written by `scripts/run_part3.py` and `outputs/headline_values.csv`.", "",
     "Pins: " + "; ".join(f"{k} `{v}`" for k, v in pins.items()), "", "ROBUST-bar checks cover criteria i, ii, iii (amine count only, via b05all), iv, v; vi (independent verification) is not re-run for any rule.", ""]
for sec, g in df.groupby("section", sort=False):
    L += [f"## {sec}", "", "| item | quantity | value | support | note |", "|---|---|---|---|---|"]
    for _, r in g.iterrows(): L.append(f"| {r['item']} | {r.quantity} | {r.value} | {r.support if isinstance(r.support, str) else ''} | {r.note if isinstance(r.note, str) else ''} |")
    L.append("")
open(os.path.join(FOLDER, "outputs", "part3_numbers.md"), "w").write("\n".join(L))
print(len(df), "rows written; the amine count passes every checked ROBUST criterion:", robust_b1)
