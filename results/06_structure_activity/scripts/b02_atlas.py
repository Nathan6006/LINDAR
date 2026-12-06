"""B02: collinearity clusters (complete-linkage, |Spearman|>0.9 within the unique-lipid pool), representatives,
the 'independent of size' table, and the final ranked atlas with status tags.  Inputs: b01_* outputs.
Outputs: outputs/cache/b02_clusters.csv, b02_cluster_corr_size.csv, b02_atlas_vitro.csv, b02_atlas_vivo.csv, b02_independent_of_size.csv
Run: python3 -I results/06_structure_activity/scripts/b02_atlas.py   (after b01)
Tag rule (declared once, applied to every feature in the arm's family; family = features with >=2 labs):
  survive(v)   = same sign as raw pooled AND p<0.05 in variant v (audit-clean needs >=4 labs, otherwise 'underpowered' = fail)
  consistent   = majority-sign share of labs >= 0.75
  lolo_ok      = LOLO min and max pooled rho both have the raw sign AND every LOLO p < 0.05
  split_ok     = lab-split (1000 splits) hit rate >=5% AND validated-fraction >= 0.5
  surv_hastail = same sign & p<0.05 on lipids with tail_total_C>0 (b07; guards the tail-detector artefact)
  REPLICATES   = raw p<0.05, BH q<0.10, consistent, lolo_ok, survive(audit, caveat, chem, hastail), split_ok
  HETEROGENEOUS= raw p<0.05 but not consistent
  SUGGESTIVE   = raw p<0.05 (any) not meeting the above
  NULL         = raw p>=0.2 ; 'WEAK' = 0.05<=p<0.2
  CONTRADICTS-PRIOR-FIELD-RULE = status REPLICATES or SUGGESTIVE with sign opposite to FOLK[feature]
Size tag (applied to the raw-significant): SIZE_INDEPENDENT if all of adj_heavy/adj_mass/adj_ntails keep sign and p<0.05;
SIZE_PARTIAL if adj_heavy does; else SIZE_EXPLAINED; SIZE_PROXY (overrides) if |Spearman with Heavy.Atoms| > 0.9 in the lipid pool.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, p3lib, b_common as bc
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

FOLK = {  # +1 = field-folk expectation that MORE of this raises transfection (my paraphrase; see report)
    "n_cc_double": +1, "num_unsaturated_cc_bonds": +1, "tail_dbl_total": +1, "tail_unsat_frac": +1,
    "tail_branched": +1, "tail_branch_pts": +1, "n_tails": +1, "n_tail_arms6": +1, "LogP": +1, "n_disulfide": +1,
    "n_tertiary_amine": +1, "n_basic_N": +1,
}
V = pd.read_csv(os.path.join(bc.OUT, "b01_variants.csv"))
LO = pd.read_csv(os.path.join(bc.OUT, "b01_lolo.csv"))
SP = pd.read_csv(os.path.join(bc.OUT, "b01_labsplit.csv"))
HT = pd.read_csv(os.path.join(bc.OUT, "b07_hastail.csv"))   # run b07 first: raw rho on lipids with tail_total_C>0

# ------------------------------------------------------------ clusters over the unique-lipid pool
pool = pd.concat([bc.lipid_tab(p3lib.load(a)) for a in ("vitro", "vivo")]).drop_duplicates("IL_SMILES")
feats = [f for f in bc.feat_names() if f in pool.columns]
P = pool[list(dict.fromkeys(feats + ["Heavy.Atoms", "ExactMolWt"]))].astype(float)
P = P.loc[:, P.nunique() > 1]
R = P.rank().corr(method="pearson")      # Spearman via ranks (NaN-pairwise)
Rf = R.fillna(0).values; np.fill_diagonal(Rf, 1.0)
names = list(R.columns)
D = 1 - np.abs(Rf); D = (D + D.T) / 2; np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="complete")
cl = fcluster(Z, t=0.1, criterion="distance")        # complete linkage: every pair |rho|>0.9
rows = []
for c in sorted(set(cl)):
    mem = [names[i] for i in np.where(cl == c)[0]]
    if len(mem) == 1: rep = mem[0]
    else:
        sub = np.abs(R.loc[mem, mem].fillna(0).values); rep = mem[int(np.argmax(sub.sum(1)))]
    for m in mem:
        rows.append(dict(cluster=int(c), feature=m, representative=rep, is_rep=(m == rep), cluster_size=len(mem),
                         rho_to_heavy=float(R.loc[m, "Heavy.Atoms"]) if "Heavy.Atoms" in R else np.nan,
                         rho_to_mass=float(R.loc[m, "ExactMolWt"]) if "ExactMolWt" in R else np.nan,
                         rho_to_ntails=float(R.loc[m, "n_tails"]) if "n_tails" in R else np.nan, n_pool_lipids=int(P[m].notna().sum())))
CL = pd.DataFrame(rows); CL.to_csv(os.path.join(bc.OUT, "b02_clusters.csv"), index=False)
Rr = R.copy(); Rr.to_csv(os.path.join(bc.OUT, "b02_pool_spearman_matrix.csv.gz"), compression="gzip")
print("pool lipids", len(pool), "features", len(names), "clusters", len(set(cl)), "multi-member", int((CL.groupby("cluster").size() > 1).sum()))

# ------------------------------------------------------------ atlas
def getv(arm, var):
    return V[(V.arm == arm) & (V.variant == var)].set_index("feature")


def tag_table(arm):
    raw = getv(arm, "raw")
    out = raw[["rho", "ci_lo", "ci_hi", "p", "q", "n_labs", "n_blocks", "n_lipids", "I2", "labs_pos", "labs_neg", "med_block_rho"]].copy()
    out["maj_share"] = out[["labs_pos", "labs_neg"]].max(axis=1) / (out.labs_pos + out.labs_neg)
    for v in ("adj_heavy", "adj_mass", "adj_ntails", "audit", "caveat", "chem"):
        t = getv(arm, v)
        out[f"rho_{v}"] = t.rho.reindex(out.index); out[f"p_{v}"] = t.p.reindex(out.index); out[f"nlabs_{v}"] = t.n_labs.reindex(out.index)
    lo = LO[(LO.arm == arm) & (LO.variant == "raw")].set_index("feature")
    out["lolo_min"] = lo.lolo_min.reindex(out.index); out["lolo_max"] = lo.lolo_max.reindex(out.index); out["lolo_maxp"] = lo.lolo_maxp.reindex(out.index)
    out["lolo_lab_of_min"] = lo.lolo_lab_of_min.reindex(out.index)
    sp = SP[(SP.arm == arm) & (SP.variant == "raw")].set_index("feature")
    out["split_frac_hit"] = sp.frac_hit.reindex(out.index); out["split_frac_validated"] = sp.frac_validated.reindex(out.index)
    sp2 = SP[(SP.arm == arm) & (SP.variant == "adj_heavy")].set_index("feature")
    out["splitadj_frac_hit"] = sp2.frac_hit.reindex(out.index); out["splitadj_frac_validated"] = sp2.frac_validated.reindex(out.index)
    s = np.sign(out.rho)

    def surv(v, minlabs=3):
        return (np.sign(out[f"rho_{v}"]) == s) & (out[f"p_{v}"] < 0.05) & (out[f"nlabs_{v}"] >= minlabs)
    h = HT[(HT.arm == arm) & (HT.variant == "hastail_raw")].set_index("feature")
    out["rho_hastail"] = h.rho.reindex(out.index); out["p_hastail"] = h.p.reindex(out.index); out["nlabs_hastail"] = h.n_labs.reindex(out.index)
    out["surv_hastail"] = (np.sign(out.rho_hastail) == s) & (out.p_hastail < 0.05) & (out.nlabs_hastail >= 3)
    out["surv_audit"] = surv("audit", 4); out["surv_caveat"] = surv("caveat"); out["surv_chem"] = surv("chem")
    out["consistent"] = out.maj_share >= 0.75
    out["lolo_ok"] = (np.sign(out.lolo_min) == s) & (np.sign(out.lolo_max) == s) & (out.lolo_maxp < 0.05)
    out["split_ok"] = (out.split_frac_hit >= 0.05) & (out.split_frac_validated >= 0.5)
    out["size_indep"] = (np.sign(out.rho_adj_heavy) == s) & (out.p_adj_heavy < 0.05) & (np.sign(out.rho_adj_mass) == s) & (out.p_adj_mass < 0.05) \
        & (np.sign(out.rho_adj_ntails) == s) & (out.p_adj_ntails < 0.05)
    out["size_partial"] = (np.sign(out.rho_adj_heavy) == s) & (out.p_adj_heavy < 0.05)
    out["size_tag"] = np.where(out.size_indep, "SIZE_INDEPENDENT", np.where(out.size_partial, "SIZE_PARTIAL", "SIZE_EXPLAINED"))
    out["rho_to_heavy"] = out.index.map(dict(zip(CL.feature, CL.rho_to_heavy)))
    out.loc[out.rho_to_heavy.abs() > 0.9, "size_tag"] = "SIZE_PROXY"     # |rho with Heavy.Atoms|>0.9: partialling out size is not meaningful
    st = []
    for f, r in out.iterrows():
        if r.n_labs < 3: st.append("NULL_underpowered(<3 labs)"); continue
        if r.p >= 0.2: st.append("NULL"); continue
        if r.p >= 0.05: st.append("WEAK"); continue
        if not r.consistent: st.append("HETEROGENEOUS"); continue
        full = (r.q < 0.10) and r.lolo_ok and r.surv_audit and r.surv_caveat and r.surv_chem and r.surv_hastail and r.split_ok
        st.append("REPLICATES" if full else "SUGGESTIVE")
    out["status"] = st
    out["folk_dir"] = [FOLK.get(f, np.nan) for f in out.index]
    contra = (out.folk_dir.notna()) & (np.sign(out.rho) == -out.folk_dir) & out.status.isin(["REPLICATES", "SUGGESTIVE"])
    out["status_final"] = np.where(contra, out.status + "+CONTRADICTS-PRIOR-FIELD-RULE", out.status)
    out = out.reset_index().rename(columns={"index": "feature"})
    out = out.merge(CL[["feature", "cluster", "representative", "is_rep", "cluster_size"]], on="feature", how="left")
    members = CL.groupby("cluster").feature.apply(lambda x: ";".join(sorted(x)))
    out["cluster_members"] = out.cluster.map(members)
    out["abs_rho"] = out.rho.abs()
    return out.sort_values("p")


ind_rows = []
for arm in ("vitro", "vivo"):
    A = tag_table(arm); A["arm"] = arm
    A.to_csv(os.path.join(bc.OUT, f"b02_atlas_{arm}.csv"), index=False)
    reps = A[A.is_rep.fillna(True)]
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40)
    print(f"\n== {arm}: family {len(A)}, representatives {len(reps)}; status counts"); print(A.status_final.value_counts().to_string())
    print(reps.head(25)[["feature", "rho", "n_labs", "n_blocks", "labs_pos", "labs_neg", "q", "rho_adj_heavy", "rho_adj_ntails", "rho_audit", "rho_chem", "lolo_min", "lolo_max",
                         "split_frac_hit", "split_frac_validated", "status_final", "size_tag", "cluster_size"]].round(3).to_string(index=False))
    ind_rows.append(A)
I = pd.concat(ind_rows)
ind = I[(I.p < 0.05)][["arm", "feature", "representative", "rho", "rho_adj_heavy", "p_adj_heavy", "rho_adj_mass", "p_adj_mass", "rho_adj_ntails", "p_adj_ntails",
                      "rho_to_heavy", "size_tag", "status_final"]].sort_values(["arm", "size_tag", "rho"])
ind.to_csv(os.path.join(bc.OUT, "b02_independent_of_size.csv"), index=False)
print(ind[ind.size_tag == "SIZE_INDEPENDENT"].round(3).to_string(index=False))
