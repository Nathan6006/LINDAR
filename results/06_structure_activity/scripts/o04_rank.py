"""O04: rank validated fragments, cluster redundant ones (Jaccard>0.8), compare with hand features, orthogonality.
usage: python3 -I o04_rank.py ARM
Declared rules (committed before looking at the ranking):
  HIT       RB q<0.05 (BH over the whole family, per measure) and |RB|>=0.04      (primary measure = stratified rank-biserial)
  VALIDATED HIT and lab-split validation probability sv_val/NSPLIT >= 0.25 (discovered at q<.05 AND replicated sign+p<.05 in
            held-out labs in >=25% of all random splits) and LOLO min/max RB same sign.
  SURVIVOR  VALIDATED and resid5 RB q<0.05 same sign (hand-feature-adjusted).
Redundancy: connected components of the Jaccard>0.8 co-occurrence graph (over lipids in the arm's analysis blocks), computed over
all HIT-or-near-hit fragments; representative = smallest RB p (ties: shortest name).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o_common import *
from o02_discovery import candidate_matrix
from scipy.sparse.csgraph import connected_components

NSPLIT = 200


def rd(arm, mode, var):
    return pd.read_csv(os.path.join(RES, f"o02_{arm}_{mode}_{var}_table.csv.gz"))


def main():
    arm = sys.argv[1]
    base = rd(arm, "all", "raw")
    fam = pd.read_csv(os.path.join(RES, f"o02_features_{arm}.csv.gz"))
    assert (fam.fid.values == base.fid.values).all()
    base["rb_hit"] = (base.rb_q < 0.05) & (base.rb_mu.abs() >= 0.04)
    for m, j in (("or_top10", 1), ("or_top25", 2), ("or_dead25", 3)):
        base[f"{m}_hit"] = (base[f"{m}_q"] < 0.05) & (base[f"{m}_mu"].abs() >= FLOOR[j])
    base["sv_prob"] = base.rb_sv_val / NSPLIT
    base["sv_rate"] = base.rb_sv_val / base.rb_sv_hit.replace(0, np.nan)
    base["lolo_same_sign"] = (np.sign(base.rb_lolo_min) == np.sign(base.rb_lolo_max)) & (base.rb_lolo_min != 0)
    base["validated"] = base.rb_hit & (base.sv_prob >= 0.25) & base.lolo_same_sign
    # variant columns
    for mode, var in (("nocav", "raw"), ("clean", "raw"), ("chem", "raw"), ("all", "resid5"), ("all", "resid6")):
        if not os.path.exists(os.path.join(RES, f"o02_{arm}_{mode}_{var}_table.csv.gz")): continue
        t = rd(arm, mode, var); assert (t.fid.values == base.fid.values).all()
        tag = f"{mode}_{var}" if var != "raw" else mode
        for c in ("rb_mu", "rb_se", "rb_p", "rb_q", "rb_k", "rb_pos", "rb_neg", "or_top25_mu", "or_top10_mu"):
            base[f"{tag}:{c}"] = t[c].values
    base["resid5_same_sign_q05"] = (base["all_resid5:rb_q"] < 0.05) & (np.sign(base["all_resid5:rb_mu"]) == np.sign(base.rb_mu))
    base["resid6_same_sign_q05"] = (base["all_resid6:rb_q"] < 0.05) & (np.sign(base["all_resid6:rb_mu"]) == np.sign(base.rb_mu))
    base["survivor"] = base.validated & base.resid5_same_sign_q05
    base["retain5"] = base["all_resid5:rb_mu"] / base.rb_mu
    base["retain6"] = base["all_resid6:rb_mu"] / base.rb_mu
    # ---- clustering over near-hits (q<0.2 any measure, or hit)
    anyq = base[[f"{m}_q" for m in MEAS]].min(1)
    cand = np.where((anyq < 0.2) & base.rb_mu.notna())[0]
    B, cm = candidate_matrix()
    t = lipid_blocks(arm, "all"); rows = np.unique(t.row.values)
    sub = B[rows][:, fam.col.values[cand]].tocsc().astype(np.float32)
    inter = (sub.T @ sub).toarray(); s = np.asarray(sub.sum(0)).ravel()
    J = inter / (s[:, None] + s[None, :] - inter)
    adj = sp.csr_matrix(J > 0.8)
    nc, lab = connected_components(adj, directed=False)
    base["cluster"] = -1; base.loc[base.index[cand], "cluster"] = lab
    base["cluster_size"] = base.groupby("cluster").fid.transform("size").where(base.cluster >= 0)
    base["is_rep"] = False
    for c, g in base[base.cluster >= 0].groupby("cluster"):
        g = g.assign(nl=g.name.str.len()).sort_values(["rb_p", "nl"])
        base.loc[g.index[0], "is_rep"] = True
    # ---- nearest NAMED fragment (FG / TM / BRICS / RECAP / TAIL / HEAD; any support >=5 lipids in the arm) by Jaccard on the arm's lipids
    named = np.where(cm.vocab.isin(["FG", "TM", "BRICS", "BRICSg", "RECAP", "TAIL", "HEAD"]).values)[0]
    Bn = B[rows][:, named].tocsc().astype(np.float32)
    sn = np.asarray(Bn.sum(0)).ravel(); okn = sn >= 5
    Bn = Bn[:, np.where(okn)[0]]; named_ok = named[okn]; sn = sn[okn]
    selc = np.where(base.rb_hit | base.or_top25_hit | base.or_top10_hit | base.or_dead25_hit | base.validated)[0]
    Bc = B[rows][:, fam.col.values[selc]].tocsc().astype(np.float32); sc = np.asarray(Bc.sum(0)).ravel()
    inter_n = (Bc.T @ Bn).toarray(); Jn = inter_n / (sc[:, None] + sn[None, :] - inter_n)
    for i_, ii in enumerate(selc):
        order = np.argsort(-Jn[i_])
        best = [(cm.fid.values[named_ok[o]].split(":", 1)[0] + ":" + str(cm.name.values[named_ok[o]]), float(Jn[i_, o])) for o in order[:3]]
        base.loc[base.index[ii], "nearest_named"] = "; ".join(f"{b} (J={j:.2f})" for b, j in best)
        base.loc[base.index[ii], "nearest_named_J"] = best[0][1]
    # ---- association with hand features (Spearman over lipids in analysis blocks)
    ft = p3meta.feat_table().merge(pd.read_csv(os.path.join(RES, "o01_lipids.csv.gz")), on="IL_SMILES").drop_duplicates("flat")
    fi = pd.read_csv(os.path.join(RES, "o01_flat_index.csv.gz")); fi["row"] = np.arange(len(fi))
    ft = ft.merge(fi[["flat", "row"]], on="flat").set_index("row")
    ft["Heavy.Atoms"] = ft["heavy"]
    hf = ["n_basic_N", "tail_total_C", "LogP", "n_tail_arms6", "n_N_with_methyl", "Heavy.Atoms"]
    if "LogP" not in ft.columns:
        pass
    Hm = ft.reindex(rows)[[c for c in hf if c in ft.columns]]
    if "LogP" not in Hm.columns:
        d = p3lib.load(arm).drop_duplicates("IL_SMILES")[["IL_SMILES", "LogP"]].merge(pd.read_csv(os.path.join(RES, "o01_lipids.csv.gz")), on="IL_SMILES").drop_duplicates("flat")
        d = d.merge(fi[["flat", "row"]], on="flat").set_index("row"); Hm["LogP"] = d.reindex(rows)["LogP"].values
    sel = np.where(base.validated | base.rb_hit | base.or_top25_hit | base.or_top10_hit | base.or_dead25_hit)[0]
    Bs = B[rows][:, fam.col.values[sel]].toarray()
    for c in Hm.columns:
        x = stats.rankdata(Hm[c].fillna(Hm[c].median()).values)
        cors = []
        for k in range(Bs.shape[1]):
            f = Bs[:, k]
            cors.append(np.corrcoef(stats.rankdata(f), x)[0, 1] if f.std() > 0 else np.nan)
        base.loc[base.index[sel], f"rho_{c}"] = cors
    base.to_csv(os.path.join(RES, f"o04_{arm}_ranked.csv.gz"), index=False)
    # ---- summary
    summ = dict(arm=arm, family=int(len(base)),
                n_rb_hit=int(base.rb_hit.sum()), n_or_top10_hit=int(base.or_top10_hit.sum()), n_or_top25_hit=int(base.or_top25_hit.sum()),
                n_or_dead25_hit=int(base.or_dead25_hit.sum()), n_validated=int(base.validated.sum()), n_survivor=int(base.survivor.sum()),
                n_validated_clusters=int(base[base.validated].cluster.nunique()), n_survivor_clusters=int(base[base.survivor].cluster.nunique()),
                n_hit_clusters=int(base[base.rb_hit].cluster.nunique()),
                n_validated_pos=int((base.validated & (base.rb_mu > 0)).sum()), n_validated_neg=int((base.validated & (base.rb_mu < 0)).sum()),
                validated_by_vocab=base[base.validated].vocab.value_counts().to_dict(), hit_by_vocab=base[base.rb_hit].vocab.value_counts().to_dict(),
                family_by_vocab=base.vocab.value_counts().to_dict())
    json.dump(summ, open(os.path.join(RES, f"o04_{arm}_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    v = base[base.validated & base.is_rep].sort_values("rb_p")
    print(v[["fid", "name", "n_lip", "n_labs", "rb_mu", "rb_q", "rb_k", "rb_pos", "rb_neg", "or_top25_mu", "sv_prob", "retain5", "survivor"]].head(60).to_string())


if __name__ == "__main__":
    main()
