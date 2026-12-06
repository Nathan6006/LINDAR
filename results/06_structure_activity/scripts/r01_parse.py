"""R01: parse every lipid in the corpus with OWN parser r_arch.py -> outputs/cache/r01_arch.csv.gz (one row per IL_SMILES),
outputs/cache/r01_domains.csv.gz (one row per tail domain), outputs/cache/r01_validation.txt (30 random molecules printed with parse),
outputs/cache/r01_vs_p3feat.csv (agreement with p3feat n_tails / tail_total_C)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3lib, r_arch
def main():
    smis = sorted(set(p3lib.both().IL_SMILES) - {""})
    t0 = time.time()
    rows, drows, fail = [], [], 0
    from multiprocessing import Pool
    with Pool(int(os.environ.get("P3_NPROC", "6"))) as pool:
        res = pool.map(r_arch.parse, smis, chunksize=200)
    for s, r in zip(smis, res):
        if r[0] is None:
            fail += 1; continue
        sm, doms = r
        sm["IL_SMILES"] = s
        rows.append(sm)
        for k, d in enumerate(doms):
            dd = {kk: (json.dumps(v) if isinstance(v, (list, dict)) else v) for kk, v in d.items()}
            dd["IL_SMILES"] = s; dd["dom_i"] = k; drows.append(dd)
    A = pd.DataFrame(rows); D = pd.DataFrame(drows)
    A.to_csv(os.path.join(p3lib.OUT, "r01_arch.csv.gz"), index=False, compression="gzip")
    D.to_csv(os.path.join(p3lib.OUT, "r01_domains.csv.gz"), index=False, compression="gzip")
    print("parsed", len(A), "fail", fail, "domains", len(D), "sec", round(time.time() - t0, 1))
    # agreement with p3feat (a CHECK of independence/consistency, not an input)
    F = pd.read_csv(os.path.join(p3lib.OUT, "mol_features.csv.gz"))[["IL_SMILES", "n_tails", "tail_total_C", "n_tail_arms6", "tail_dbl_total", "tail_branched", "has_tail"]]
    M = A.merge(F, on="IL_SMILES", suffixes=("", "_p3"))
    out = []
    for a, b in [("n_dom", "n_tails"), ("tail_C", "tail_total_C"), ("n_arms", "n_tail_arms6"), ("n_dbl", "tail_dbl_total"), ("any_branched", "tail_branched"), ("has_tail", "has_tail_p3")]:
        x = M[a].astype(float); y = M[b].astype(float)
        out.append(dict(mine=a, p3feat=b, n=len(M), exact_agree=float((x == y).mean()), spearman=float(pd.Series(x).corr(pd.Series(y), method="spearman")),
                        mean_diff=float((x - y).mean())))
    pd.DataFrame(out).to_csv(os.path.join(p3lib.OUT, "r01_vs_p3feat.csv"), index=False)
    print(pd.DataFrame(out).to_string())
    print(A.has_tail.value_counts(), A.n_dom.value_counts().sort_index().head(10), A.n_arms.value_counts().sort_index().head(12))
    print("link_mode counts"); print(A.link_mode.value_counts())
    print("dbl geometry: Z", A.dbl_Z.sum(), "E", A.dbl_E.sum(), "unspec", A.dbl_unspec.sum())
    print(A[["n_ring_tail", "n_arm_OH", "n_arm_hetero", "F_in_tail", "has_F", "has_Si", "has_sterol", "n_leaf_alkyne", "n_leaf_vinyl"]].astype(bool).sum())
    # validation sample
    rng = np.random.RandomState(20261124)
    idx = rng.choice(len(A), 30, replace=False)
    with open(os.path.join(p3lib.OUT, "r01_validation.txt"), "w") as f:
        for i in idx:
            s = A.IL_SMILES.iloc[i]; sm, doms = r_arch.parse(s)
            f.write(f"### {i} {s}\n")
            f.write(f"  heavy={sm['n_heavy']} n_dom={sm['n_dom']} n_arms={sm['n_arms']} tail_C={sm['tail_C']} headN={sm['n_head_N']} link_mode={sm['link_mode']} dbl={sm['n_dbl']} branched_dom={sm['n_branched_dom']} spacerC={sm['spacer_C']}\n")
            for d in doms:
                f.write(f"    dom: C={d['n_C']} arms={d['arm_lens']} attach={d['attach']} dN_link={d['d_N_link']} branch_pos={d['branch_pos']} sideshort={d['short_sizes']} dbl={d['n_dbl']}@{d['dpos']} omega={d['omegas']} geom={d['geoms']} extra={ {k:v for k,v in d['extra'].items() if v} }\n")


if __name__ == '__main__':
    main()
