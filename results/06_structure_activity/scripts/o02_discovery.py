"""O02: fragment discovery scan for one (arm, mode, variant).
usage: python3 -I o02_discovery.py ARM MODE VARIANT [NSPLIT]
  ARM     vitro | vivo
  MODE    all | nocav | clean | chem          (row filters, as stream G)
  VARIANT raw | resid5 | resid6 | res1-<covariate> | resout-<covariate>                (value replaced by within-block residual on the 5 hand features [+Heavy.Atoms])
The tested family is fixed by the arm's 'all'/raw support (>=50 lipids and >=4 labs) so variants are comparable;
the family is written once to outputs/cache/o02_features_ARM.csv.gz.
Outputs: outputs/cache/o02_ARM_MODE_VARIANT_table.csv.gz, ..._ZV.npz, ..._summary.json
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o_common import *

MIN_LIP, MIN_LABS = 50, 4


def candidate_matrix():
    X = sp.load_npz(os.path.join(RES, "o01_fragmat.npz")).tocsr()
    meta = pd.read_csv(os.path.join(RES, "o01_fragmeta.csv.gz"))
    B1 = (X >= 1).astype(np.float32).tocsc()
    B2 = (X >= 2).astype(np.float32).tocsc()
    n2 = np.asarray(B2.sum(0)).ravel()
    keep2 = np.where(n2 >= MIN_LIP)[0]
    B = sp.hstack([B1, B2[:, keep2]], format="csr")
    m1 = meta.copy(); m1["fid"] = m1.key; m1["thr"] = 1
    m2 = meta.iloc[keep2].copy(); m2["fid"] = m2.key + "|>=2"; m2["thr"] = 2
    cm = pd.concat([m1, m2], ignore_index=True)
    return B, cm


def feature_family(arm, B, cm):
    path = os.path.join(RES, f"o02_features_{arm}.csv.gz")
    t = lipid_blocks(arm, "all")
    rows = np.unique(t.row.values)
    sub = B[rows]
    nl = np.asarray(sub.sum(0)).ravel()
    # labs: lipid -> set of labs (a lipid seen by a lab if it is in any of its blocks)
    lab_of = t.drop_duplicates(["row", "lab"])[["row", "lab"]]
    labs = sorted(lab_of.lab.unique()); li = {l: i for i, l in enumerate(labs)}
    ri = {r: i for i, r in enumerate(rows)}
    M = sp.csr_matrix((np.ones(len(lab_of)), ([li[l] for l in lab_of.lab], [ri[r] for r in lab_of.row])), shape=(len(labs), len(rows)))
    nlab = np.asarray(((M @ sub) > 0).sum(0)).ravel()
    ok = (nl >= MIN_LIP) & (nlab >= MIN_LABS)
    fam = cm.iloc[np.where(ok)[0]].copy(); fam["col"] = np.where(ok)[0]
    fam["n_lip"] = nl[ok]; fam["n_labs"] = nlab[ok]; fam["prev"] = nl[ok] / len(rows)
    fam.to_csv(path, index=False)
    return fam


def main():
    arm, mode, variant = sys.argv[1:4]
    nsplit = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    t0 = time.time()
    B, cm = candidate_matrix()
    famp = os.path.join(RES, f"o02_features_{arm}.csv.gz")
    fam = pd.read_csv(famp) if os.path.exists(famp) else feature_family(arm, B, cm)
    Bs = B[:, fam.col.values].tocsr()
    t = lipid_blocks(arm, mode)
    if variant == "resid5": t["value"] = residualise(t, HAND)
    elif variant == "resid6": t["value"] = residualise(t, HAND, extra_size=True)
    elif variant == "resid6q": t["value"] = residualise(t, HAND, extra_size=True, quad=True)   # + squared terms of continuous covariates
    elif variant.startswith("res1-"): t["value"] = residualise(t, [variant.split("-", 1)[1]])          # residualise on ONE covariate
    elif variant.startswith("resout-"):                                                                # residualise on all hand features + HA EXCEPT one
        t["value"] = residualise(t, [c for c in HAND if c != variant.split("-", 1)[1]], extra_size=True)
    strat_col = "Heavy.Atoms"
    if variant == "strat-tailC": strat_col = "tail_total_C"; variant_val = "raw"
    elif variant == "strat-LogP": strat_col = "LogP"
    blocks = make_blocks(t, Bs, strat_col)
    labs = sorted(set(b.lab for b in blocks))
    print(arm, mode, variant, "family", len(fam), "blocks", len(blocks), "labs", len(labs), "lipids", t.flat.nunique(), round(time.time() - t0), flush=True)
    Z, V = run_pass(blocks, labs)
    print("pass done", round(time.time() - t0), flush=True)
    M = meta_all(Z, V, 4)
    lo_min, lo_max, lo_pmax = lolo(Z, V, 3)
    tab = fam[["fid", "vocab", "name", "thr", "n_lip", "n_labs", "prev"]].copy()
    for j, m in enumerate(MEAS):
        tab[f"{m}_mu"] = M["mu"][:, j]; tab[f"{m}_se"] = M["se"][:, j]; tab[f"{m}_p"] = M["p"][:, j]
        tab[f"{m}_q"] = bh(M["p"][:, j]); tab[f"{m}_I2"] = M["I2"][:, j]; tab[f"{m}_k"] = M["k"][:, j]
        tab[f"{m}_pos"] = M["pos"][:, j]; tab[f"{m}_neg"] = M["neg"][:, j]
        tab[f"{m}_lolo_min"] = lo_min[:, j]; tab[f"{m}_lolo_max"] = lo_max[:, j]; tab[f"{m}_lolo_pmax"] = lo_pmax[:, j]
    sv = split_validation(Z, V, nsplit, seed=7)
    for j, m in enumerate(MEAS):
        tab[f"{m}_sv_hit"] = sv["hit"][:, j]; tab[f"{m}_sv_val"] = sv["val"][:, j]; tab[f"{m}_sv_ho"] = sv["ho"][:, j]
    tag = f"{arm}_{mode}_{variant}"
    tab.to_csv(os.path.join(RES, f"o02_{tag}_table.csv.gz"), index=False)
    np.savez_compressed(os.path.join(RES, f"o02_{tag}_ZV.npz"), Z=Z.astype(np.float32), V=V.astype(np.float32), labs=np.array(labs))
    summ = dict(arm=arm, mode=mode, variant=variant, family=int(len(fam)), n_blocks=len(blocks), n_labs=len(labs),
                n_lipids=int(t.flat.nunique()), nsplit=nsplit, measures=MEAS,
                mean_hits_per_split=sv["nh"].mean(0).tolist(), mean_validated_per_split=sv["nv"].mean(0).tolist(),
                mean_signkept_per_split=sv["nsign"].mean(0).tolist(),
                pooled_val_rate=(sv["nv"].sum(0) / np.maximum(sv["nh"].sum(0), 1)).tolist(),
                pooled_sign_rate=(sv["nsign"].sum(0) / np.maximum(sv["nh"].sum(0), 1)).tolist(),
                n_q05_full=[int((tab[f"{m}_q"] < 0.05).sum()) for m in MEAS],
                n_q05_full_floor=[int(((tab[f"{m}_q"] < 0.05) & (tab[f"{m}_mu"].abs() >= FLOOR[j])).sum()) for j, m in enumerate(MEAS)],
                blocks=[dict(block=b.name, lab=b.lab, n=b.n) for b in blocks], seconds=round(time.time() - t0))
    json.dump(summ, open(os.path.join(RES, f"o02_{tag}_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "blocks"}), flush=True)


if __name__ == "__main__":
    main()
