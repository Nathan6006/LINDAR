"""H06: amine-architecture rules. For each architecture contrast (binary or ordinal, defined inside a lipid subset) estimate within-block
association with Experiment_value (rank-based: lab-level RE of Fisher-z Spearman; binary: also standardized mean difference dz in
within-block z units on OLS residuals), lab-level RE, under controls: raw | size | size+n_basic_N | size+n_basic_N+pk1 (rule).
Cohorts: all, clean, nocaveat, chem. Arms: vitro, vivo(liver, spleen, lung, all).  Outputs outputs/cache/h06_arch.csv, h06_labsplit.csv
"""
import sys, os, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h_common as hc, p3meta, e_common as ec

# name: (subset query, feature expression -> column to be created, kind)
def add_cols(t):
    t = t.copy()
    nN = t.n_basic_N
    t["nN_is2"] = (nN == 2).astype(float).where(nN.isin([1, 2]))
    t["nN_is3"] = (nN == 3).astype(float).where(nN.isin([1, 3]))
    t["nN_ge4"] = (nN >= 4).astype(float).where(nN.isin([1]) | (nN >= 4))
    t["nN_is3_vs2"] = (nN == 3).astype(float).where(nN.isin([2, 3]))
    t["nN_is4_vs2"] = (nN == 4).astype(float).where(nN.isin([2, 4]))
    t["tert_vs_sec"] = (t.top_nsub == 3).astype(float).where(t.top_nsub.isin([2, 3]) & (t.top_kind == "amine"))
    amine = (t.top_kind == "amine")
    t["cyclic_top"] = t.top_in_ring.astype(float).where(amine & t.top_nsub.eq(3))
    t["morph_vs_acyclic"] = t.top_morpholine.astype(float).where(amine & t.top_nsub.eq(3) & ((t.top_morpholine == 1) | (t.top_in_ring == 0)))
    t["morph_vs_otherring"] = t.top_morpholine.astype(float).where(amine & t.top_nsub.eq(3) & (t.top_in_ring == 1))
    t["pipz_vs_acyclic"] = t.top_piperazine.astype(float).where(amine & t.top_nsub.eq(3) & ((t.top_piperazine == 1) | (t.top_in_ring == 0)))
    t["piperidine_vs_acyclic"] = t.top_piperidine.astype(float).where(amine & t.top_nsub.eq(3) & ((t.top_piperidine == 1) | (t.top_in_ring == 0)))
    t["pyrrolidine_vs_acyclic"] = t.top_pyrrolidine.astype(float).where(amine & t.top_nsub.eq(3) & ((t.top_pyrrolidine == 1) | (t.top_in_ring == 0)))
    t["hydroxyethyl_top"] = t.top_hydroxyethyl.astype(float).where(amine & t.top_nsub.eq(3))
    t["NMe2_vs_other_tert"] = (t.top_n_methyl >= 2).astype(float).where(amine & t.top_nsub.eq(3) & (t.top_in_ring == 0))
    t["N_methyl_count_tert"] = t.top_n_methyl.where(amine & t.top_nsub.eq(3) & (t.top_in_ring == 0))
    t["imidazole_site"] = ((t.top_kind == "imidazole") | (t.n_imidazole > 0)).astype(float)
    t["minNN_dist_poly"] = t.min_N_N_dist.where(nN >= 2)
    t["minNN_le3_poly"] = (t.min_N_N_dist <= 3).astype(float).where(nN >= 2)
    t["minNN_le4_poly"] = (t.min_N_N_dist <= 4).astype(float).where(nN >= 2)
    t["top_ester_le3_g"] = t.top_ester_le3.astype(float).where(t.n_ester > 0)
    t["top_ester_le4_g"] = t.top_ester_le4.astype(float).where(t.n_ester > 0)
    t["N_ester_dist"] = t.min_N_ester_dist.where(t.n_ester > 0)
    t["top_amide_le4_g"] = t.top_amide_le4.astype(float).where(t.n_amide > 0)
    t["N_amide_dist"] = t.min_N_amide_dist.where(t.n_amide > 0)
    t["N_OH_dist"] = t.min_N_OH_dist.where(t.n_hydroxyl > 0)
    t["top_OH_le3_g"] = t.top_OH_le3.astype(float).where(amine)
    t["EWG3_any"] = (t.n_EWG_within3_of_N > 0).astype(float)
    t["EWG3_count"] = t.n_EWG_within3_of_N.astype(float)
    t["ester_not_amide_vs_amide_not_ester"] = (t.n_ester > 0).astype(float).where(((t.n_ester > 0) & (t.n_amide == 0)) | ((t.n_amide > 0) & (t.n_ester == 0)))
    t["has_amide_vs_none"] = (t.n_amide > 0).astype(float)
    t["has_ester_vs_none"] = (t.n_ester > 0).astype(float)
    t["n_ester_count"] = t.n_ester.astype(float)
    t["n_amide_count"] = t.n_amide.astype(float)
    t["n_hydroxyl_count"] = t.n_hydroxyl.astype(float)
    t["has_ring_N_basic_any"] = (t.ring_N_basic > 0).astype(float)
    t["weakest_site_pk"] = t.pk_min
    t["shift_beta_hetero_top"] = t.top_shift_beta_hetero
    return t

BIN = ["nN_is2", "nN_is3", "nN_ge4", "nN_is3_vs2", "nN_is4_vs2", "tert_vs_sec", "cyclic_top", "morph_vs_acyclic", "morph_vs_otherring", "pipz_vs_acyclic",
       "piperidine_vs_acyclic", "pyrrolidine_vs_acyclic", "hydroxyethyl_top", "NMe2_vs_other_tert", "imidazole_site", "minNN_le3_poly", "minNN_le4_poly",
       "top_ester_le3_g", "top_ester_le4_g", "top_amide_le4_g", "top_OH_le3_g", "EWG3_any", "ester_not_amide_vs_amide_not_ester", "has_amide_vs_none", "has_ester_vs_none"]
CONT = ["N_methyl_count_tert", "minNN_dist_poly", "N_ester_dist", "N_amide_dist", "N_OH_dist", "EWG3_count", "n_ester_count", "n_amide_count", "n_hydroxyl_count",
        "shift_beta_hetero_top", "weakest_site_pk"]
CTRL = {"raw": (), "size": ("Heavy.Atoms",), "size_nN": ("Heavy.Atoms", "n_basic_N"), "size_nN_pk1": ("Heavy.Atoms", "n_basic_N", "pk1")}

def resid(y, Z):
    Z = np.column_stack([np.ones(len(y))] + [stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None); return y - Z @ b

def blocks_dz(t, f, ctrl, min_n=15, minor=5):
    out = []
    for bk, g in t.groupby("eblock"):
        x = g[f].values.astype(float); y = g.value.values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if ctrl:
            Zc = g[list(ctrl)].values.astype(float); m &= np.isfinite(Zc).all(1)
        if m.sum() < min_n: continue
        x = x[m]; y = y[m]
        if ctrl: y = resid(y, Zc[m])
        a = y[x == 1]; b = y[x == 0]
        if len(a) < minor or len(b) < minor: continue
        sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        var = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
        out.append(dict(block=bk, lab=g.lab.iloc[0], dz=a.mean() - b.mean(), var=var, n=len(x), n1=len(a), n0=len(b)))
    return pd.DataFrame(out)

def re_dz(B):
    if len(B) == 0: return None
    B = B.copy(); B["w"] = 1 / B["var"]
    L = B.groupby("lab").apply(lambda g: pd.Series(dict(z=np.average(g.dz, weights=g.w), w=g.w.sum(), nb=len(g))), include_groups=False).reset_index()
    if len(L) < 2: return None
    mu, se, tau2, I2 = p3meta.re_meta(L.z.values, 1 / L.w.values)
    lo = [p3meta.re_meta(L.z.values[L.lab != l], 1 / L.w.values[L.lab != l])[0] for l in L.lab] if len(L) > 2 else [np.nan]
    return dict(dz=mu, dz_lo=mu - 1.96 * se, dz_hi=mu + 1.96 * se, dz_p=2 * stats.norm.sf(abs(mu / se)), dz_I2=I2, dz_pos=int((L.z > 0).sum()), dz_neg=int((L.z < 0).sum()),
                dz_lolo_min=min(lo), dz_lolo_max=max(lo), dz_k=len(L), dz_blocks=len(B), dz_n=int(B.n.sum()), dz_n1=int(B.n1.sum()), dz_n0=int(B.n0.sum()))

if __name__ == "__main__":
    rows = []; labz = []
    ARMS = [("vitro", "all"), ("vivo", "all"), ("vivo", "liver"), ("vivo", "spleen"), ("vivo", "lung")]
    for arm, grp in ARMS:
        for coh in hc.COHORTS:
            t0 = hc.target_group(hc.tab(arm, coh), grp)
            if t0.empty: continue
            t = add_cols(t0)
            for f in BIN + CONT:
                for cn, ctrl in CTRL.items():
                    if f in ctrl: continue
                    isb = f in BIN
                    b = hc.blocks_est(t, f, ctrl, min_n=15, min_levels=2 if isb else 3, minor=5 if isb else 0)
                    if len(b) == 0: continue
                    s = hc.summarize(b)
                    if s is None: continue
                    s.update(arm=arm, group=grp, cohort=coh, feature=f, ctrl=cn, kind="bin" if isb else "cont")
                    if isb:
                        d = re_dz(blocks_dz(t, f, ctrl))
                        if d: s.update(d)
                    rows.append(s)
                    if arm == "vitro" and coh == "all" and cn in ("raw", "size", "size_nN"):
                        L = hc.lab_z(b); L["feature"] = f; L["ctrl"] = cn; labz.append(L)
        print(arm, grp, len(rows), flush=True)
    R = pd.DataFrame(rows)
    R["q_bh"] = np.nan
    for k, g in R.groupby(["arm", "group", "cohort", "ctrl"]):
        R.loc[g.index, "q_bh"] = hc.bh(g.p.fillna(1).values)
    R.to_csv(os.path.join(hc.RES, "h06_arch.csv"), index=False)
    L = pd.concat(labz); L.to_csv(os.path.join(hc.RES, "h06_labz_vitro.csv"), index=False)
    out = []; rng = np.random.default_rng(1)
    for ctrl in ("raw", "size", "size_nN"):
        Lc = L[L.ctrl == ctrl]; labs = sorted(Lc.lab.unique()); feats = sorted(Lc.feature.unique())
        for sp in range(300):
            perm = rng.permutation(labs); A = set(perm[: len(labs) // 2]); B_ = set(perm[len(labs) // 2:])
            disc = []
            for f in feats:
                d = hc.re_from_lab(Lc[(Lc.feature == f) & Lc.lab.isin(A)])
                if d and np.isfinite(d["p"]): disc.append((f, d["mu"], d["p"]))
            if not disc: continue
            q = hc.bh(np.array([x[2] for x in disc]))
            for (f, mu, p), qq in zip(disc, q):
                if qq < 0.1:
                    v = hc.re_from_lab(Lc[(Lc.feature == f) & Lc.lab.isin(B_)])
                    out.append(dict(ctrl=ctrl, split=sp, feature=f, mu_disc=mu, mu_val=v["mu"] if v else np.nan, p_val=v["p"] if v else np.nan))
    S = pd.DataFrame(out)
    sm = S.groupby(["ctrl", "feature"]).apply(lambda g: pd.Series(dict(n_hits=len(g), sign_keep=(np.sign(g.mu_disc) == np.sign(g.mu_val)).mean(),
            sig_keep=((np.sign(g.mu_disc) == np.sign(g.mu_val)) & (g.p_val < 0.05)).mean())), include_groups=False).reset_index()
    sm.to_csv(os.path.join(hc.RES, "h06_labsplit.csv"), index=False)
    pd.set_option("display.width", 250)
    v = R[(R.arm == "vitro") & (R.cohort == "all")]
    print(v.pivot_table(index="feature", columns="ctrl", values="mu").round(3).to_string())
