"""P01: unified hierarchical model, main fits. Output outputs/cache/p01_*.csv. Run: python3 -I p01_fit_main.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p_common import *
from multiprocessing import Pool

ALT = ["tail_total_C", "h5", "pk1_low", "logp_raw"]
SINGLE = PRIMARY + ALT
COHORTS = ["all", "clean", "dropflag", "nocaveat", "chem"]


def jobs():
    J = []
    for arm in ("vitro", "vivo"):
        for coh in COHORTS:
            J.append(dict(arm=arm, cohort=coh, feats=PRIMARY, tag=f"{arm}|{coh}|joint|z"))
        for spec in ("joint_tailtotal", "joint_h5", "joint_pk1low", "joint_recipe"):
            J.append(dict(arm=arm, cohort="all", feats=SPECS[spec], tag=f"{arm}|all|{spec}|z"))
        for ym in ("sd", "rank"):
            J.append(dict(arm=arm, cohort="all", feats=PRIMARY, ymode=ym, tag=f"{arm}|all|joint|{ym}"))
        J.append(dict(arm=arm, cohort="all", feats=PRIMARY, levels=("lab", "block"), tag=f"{arm}|all|joint2level|z"))
        for coh in COHORTS:
            for f in SINGLE:
                J.append(dict(arm=arm, cohort=coh, feats=[f], tag=f"{arm}|{coh}|marg:{f}|z"))
                if f != "size":
                    J.append(dict(arm=arm, cohort=coh, feats=[f, "size"], tag=f"{arm}|{coh}|sizeadj:{f}|z"))
    return J


if __name__ == "__main__":
    J = jobs()
    t0 = time.time()
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        R = p.map(run_job, J, chunksize=1)
    print("done", len(R), time.time() - t0)
    rows, diags = [], []
    for r in R:
        arm, coh, spec, ym = r["tag"].split("|")
        n = r.get("n", {})
        dg = dict(tag=r["tag"], arm=arm, cohort=coh, spec=spec, ymode=ym, error=r.get("error", ""), **n, **{k: v for k, v in r.get("diag", {}).items() if k != "msg"},
                  msg=r.get("diag", {}).get("msg", ""))
        diags.append(dg)
        if "table" in r:
            tb = r["table"].copy()
            tb.insert(0, "ymode", ym); tb.insert(0, "spec", spec); tb.insert(0, "cohort", coh); tb.insert(0, "arm", arm)
            for k, v in n.items():
                tb[k] = v
            rows.append(tb)
    pd.concat(rows).to_csv(os.path.join(RES, "p01_fits.csv"), index=False)
    pd.DataFrame(diags).to_csv(os.path.join(RES, "p01_fit_diagnostics.csv"), index=False)
    print(pd.DataFrame(diags)[["tag", "error", "converged", "n_boundary", "proj_grad_max", "n_blocks", "n_labs"]].to_string())
