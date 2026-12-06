"""E03: cell-line x organ concordance (same-publication, same exact lipids, relaxed cargo class), each concordance
benchmarked against trivial structure proxies (tail_total_C, n_basic_N, Heavy.Atoms, LogP) correlated with the SAME in vivo values."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3lib, p3meta, e_common as ec

PROX = ["tail_total_C", "n_basic_N", "Heavy.Atoms", "LogP"]


def build(clean=None, drop_caveat=False, chem_only=False, min_n=5, strict=False):
    vt = ec.lipid_tab("vitro", clean, drop_caveat, chem_only, by_cargo=True)
    vv = ec.lipid_tab("vivo", clean, drop_caveat, chem_only, by_cargo=True)
    P = ec.pair_frames(vt, vv, "pmid", min_n)
    rows = []
    for meta, m in P:
        r = ec.spearman(m.value_vitro, m.value_vivo, min_n)
        if r is None: continue
        d = dict(meta); d["rho"] = r
        for p in PROX:
            d[f"rho_{p}_vivo"] = ec.spearman(m[p], m.value_vivo, min_n)
            d[f"rho_{p}_vitro"] = ec.spearman(m[p], m.value_vitro, min_n)
        d["proxy_absmax"] = np.nanmax([abs(d[f"rho_{p}_vivo"]) if d[f"rho_{p}_vivo"] is not None else np.nan for p in PROX])
        # partial of vitro~vivo given the two size/lipophilicity proxies tail_total_C and Heavy.Atoms
        pr = ec.partial_multi(m.value_vitro, m.value_vivo, m[["tail_total_C", "Heavy.Atoms"]].values, min_n=8)
        d["rho_partial_proxy"] = pr[0] if pr else np.nan
        rows.append(d)
    t = pd.DataFrame(rows)
    t["cell_class"] = t.cell.map(ec.CELL_CLASS).fillna("other")
    t["organ"] = t.target.map(ec.organ_class)
    t["beats_proxy"] = t.rho > t.proxy_absmax
    return t


def cell(t, by_cell, by_organ):
    out = []
    for (c, o), g in t.groupby([by_cell, by_organ]):
        g2 = g.assign(block=g.vitro_block + "#" + g.vivo_block)
        a = p3meta.aggregate(g2[["lab", "block", "rho", "n"]]) if len(g2) else None
        out.append(dict(vitro=c, vivo=o, pairs=len(g), labs=g.lab.nunique(), exps=g.exp_vivo.nunique(), lipid_items=int(g.n.sum()),
                        median_rho=g.rho.median(), lab_re_rho=a["rho_pooled"] if a else np.nan, labs_pos=int((g.groupby("lab").rho.mean() > 0).sum()),
                        median_proxy_absmax=g.proxy_absmax.median(), frac_beats_proxy=g.beats_proxy.mean(), median_partial_given_proxy=g.rho_partial_proxy.median()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    clean = set(p3lib.audited_clean_experiments())
    variants = {"all": {}, "audit_clean": dict(clean=clean), "drop_caveat": dict(drop_caveat=True), "chem_only": dict(chem_only=True), "all_min8": dict(min_n=8)}
    allr = []
    for k, kw in variants.items():
        t = build(**kw); t["variant"] = k
        t.to_csv(os.path.join(ec.RES, f"e03_pairs_{k}.csv"), index=False)
        for lvl, (a, b) in {"cellline_x_target": ("cell", "target"), "cellclass_x_organclass": ("cell_class", "organ")}.items():
            c = cell(t, a, b); c["level"] = lvl; c["variant"] = k; allr.append(c)
        # overall
        t2 = t.assign(block=t.vitro_block + "#" + t.vivo_block); ag = p3meta.aggregate(t2[["lab", "block", "rho", "n"]])
        print(k, "pairs", len(t), "labs", t.lab.nunique(), "RE rho", round(ag["rho_pooled"], 3), "p", round(ag["p_re"], 4), "frac beats proxy", round(t.beats_proxy.mean(), 3),
              "median rho", round(t.rho.median(), 3), "median proxy |rho|", round(t.proxy_absmax.median(), 3), "median partial", round(t.rho_partial_proxy.median(), 3))
    A = pd.concat(allr); A.to_csv(os.path.join(ec.RES, "e03_concordance_matrix.csv"), index=False)
    print(A[(A.variant == "all") & (A.level == "cellclass_x_organclass")].round(3).to_string())
    print(A[(A.variant == "all") & (A.level == "cellline_x_target")].round(3).to_string())
