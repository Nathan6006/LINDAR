"""E01: independent reproduction of A66's headline (same-publication exact-lipid+cargo assay-pair Spearman)
and re-expression at LAB level and at the coarser Part-3 block grain. Written from the A66 report text,
not by importing a66. Outputs outputs/cache/e01_*.csv/json."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta, e_common as ec

FINE = ["Experiment_ID", "Model_type", "Model_target", "Route_of_administration", "Experiment_method",
        "Experiment_batching", "Dose_ug_nucleicacid", "value_normalization_unit"]   # A66 BLOCK minus constant 'Model'


def prep(arm, filt, relaxed_cargo=False):
    d = p3lib.load(arm).copy()
    d = d[d.Experiment_value.notna() & (d.IL_SMILES != "") & (d.Publication_PMID != "") & (d.Cargo != "") &
          (d.Cargo_type != "") & (d.Experiment_method != "") & (d.value_normalization_unit != "")]
    d = d[(d.Experiment_ID != "BL_2023b") & (d.value_normalization_unit != "source_file")]
    d = filt(d)
    d["cg"] = d.Cargo.str.casefold() if relaxed_cargo else d.Cargo.str.casefold() + "/" + d.Cargo_type.str.casefold()
    mt = d["Model_type"].where(d["Model_type"] != "", "NA")
    d["eblock"] = d.Experiment_ID + "|" + mt + ("|" + d.Model_target.where(d.Model_target != "", "NA") + "|" + d.Route_of_administration.where(d.Route_of_administration != "", "NA") if arm == "vivo" else "")
    d["bk"] = d[FINE].astype(str).agg("|".join, axis=1)
    return d


def pair_table(vitro, vivo, grain="fine", same="pmid", min_n=5):
    """All vitro-block x vivo-block x cargo pairs with >=min_n shared exact lipids. same: 'pmid'|'lab'|'any'."""
    kb = "bk" if grain == "fine" else "eblock"
    a = vitro.groupby([kb, "cg", "IL_SMILES"]).agg(v=("Experiment_value", "median"), pmid=("Publication_PMID", "first"), lab=("lab", "first"), exp=("Experiment_ID", "first")).reset_index()
    b = vivo.groupby([kb, "cg", "IL_SMILES"]).agg(v=("Experiment_value", "median"), pmid=("Publication_PMID", "first"), lab=("lab", "first"), exp=("Experiment_ID", "first")).reset_index()
    out = []
    for (bk, cg), g in a.groupby([kb, "cg"]):
        p = g.pmid.iloc[0]; lab = g.lab.iloc[0]
        cand = b[(b.cg == cg)]
        if same == "pmid": cand = cand[cand.pmid == p]
        elif same == "lab": cand = cand[(cand.lab == lab)]
        elif same == "xlab": cand = cand[cand.lab != lab]
        elif same == "xpmid": cand = cand[cand.pmid != p]
        if cand.empty: continue
        gi = g.set_index("IL_SMILES").v
        for bk2, h in cand.groupby(kb):
            sh = gi.index.intersection(h.IL_SMILES)
            if len(sh) < min_n: continue
            x = gi.loc[sh].values; y = h.set_index("IL_SMILES").v.loc[sh].values
            r = ec.spearman(x, y, min_n)
            out.append(dict(vitro_block=bk, vivo_block=bk2, cargo=cg, pmid_vitro=p, pmid_vivo=h.pmid.iloc[0], lab_vitro=lab, lab_vivo=h.lab.iloc[0],
                            exp_vitro=g.exp.iloc[0], exp_vivo=h.exp.iloc[0], n=len(sh), rho=r))
    return pd.DataFrame(out)


def headline(pt, label):
    pt = pt.dropna(subset=["rho"])
    if pt.empty: return dict(label=label, pairs=0)
    per = pt.groupby("pmid_vitro").rho.median()
    loo = [float(np.median(per.drop(i))) for i in per.index] if len(per) > 1 else []
    pt = pt.assign(lab=pt.lab_vivo, block=pt.vitro_block + "#" + pt.vivo_block)
    ag = p3meta.aggregate(pt[["lab", "block", "rho", "n"]])
    return dict(label=label, pairs=len(pt), publications=int(per.size), median_of_pub_medians=float(per.median()),
                pubs_positive=int((per > 0).sum()), pub_min=float(per.min()), pub_max=float(per.max()),
                loo_pub_min=min(loo) if loo else None, loo_pub_max=max(loo) if loo else None, items=int(pt.n.sum()),
                median_pair_rho=float(pt.rho.median()),
                labs=int(pt.lab.nunique()), re_rho=ag and ag["rho_pooled"], re_p=ag and ag["p_re"], re_I2=ag and ag["I2"],
                labs_pos=ag and ag["labs_pos"], labs_neg=ag and ag["labs_neg"], largest_pub_pair_share=float(pt.pmid_vitro.value_counts().iloc[0] / len(pt)))


if __name__ == "__main__":
    clean = set(p3lib.audited_clean_experiments())
    filters = {
        "all": lambda d: d,
        "audit_clean": lambda d: d[d.Experiment_ID.isin(clean)],
        "drop_caveat": lambda d: d[~d.caveat],
        "chemistry_only": lambda d: d[d.design_axis == "chemistry"],
        "no_bounds": lambda d: d[~d.value_is_bound.isin(["upper", "lower"])],
    }
    res = []; allp = []
    for fn, f in filters.items():
        vt, vv = prep("vitro", f), prep("vivo", f)
        for grain in ("fine", "coarse"):
            pt = pair_table(vt, vv, grain, "pmid", 5); pt["filter"] = fn; pt["grain"] = grain; allp.append(pt)
            h = headline(pt, f"{fn}/{grain}/min5"); res.append(h)
            for mn in (3, 10) if fn == "all" else ():
                p2 = pair_table(vt, vv, grain, "pmid", mn); res.append(headline(p2, f"{fn}/{grain}/min{mn}"))
    r = pd.DataFrame(res); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(r.round(3).to_string())
    r.to_csv(os.path.join(ec.RES, "e01_a66_repro_summary.csv"), index=False)
    P = pd.concat(allp); P.to_csv(os.path.join(ec.RES, "e01_pairs_same_pub.csv.gz"), index=False, compression="gzip")
    print(P[(P["filter"] == "all") & (P.grain == "fine")].groupby("pmid_vitro").rho.agg(["size", "median", "min", "max"]).round(3))
