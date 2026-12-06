"""D02: recipe-level table. One row per (block, lipid, recipe) for every block that holds >=1 (block x lipid) cell with >=2 recipes.
Replicate rows (same lipid, same recipe) are averaged (n_rep). Output: outputs/cache/d02_recipes.csv.gz"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_common import *
R = ["HL_name", "PEG_name", "CHL_name", "fifthcomponent_name", "Aqueous_buffer", "Mixing_method", "Cargo", "Cargo_type",
     "Dialysis_buffer", "IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "fifthcomponent_molratio",
     "IL_to_nucleicacid_massratio", "IL_to_nucleicacid_chargeratio", "Dose_ug_nucleicacid", "aqueous_organic_ratio"]
clean = set(p3lib.audited_clean_experiments())
out = []
for which in ("vitro", "vivo"):
    d = prep(which)
    d["rec"] = d[R].astype(str).agg("|".join, axis=1)
    nrec = d.groupby(["block", "lipid"]).rec.transform("nunique")
    keep_blocks = set(d.block[nrec >= 2])
    x = d[d.block.isin(keep_blocks)].copy()
    g = x.groupby(["block", "lipid", "rec"], sort=False)
    t = g.agg(value=("Experiment_value", "mean"), nrep=("Experiment_value", "size"), lab=("lab", "first"),
              exp=("Experiment_ID", "first"), caveat=("caveat", "max"), dax=("design_axis", "first"),
              nrow_unused=("Experiment_value", "size"),
              **{c: (c, "first") for c in R}, IL_name=("IL_name", "first"),
              Num_carbon_in_tail=("Num_carbon_in_tail", "first"), num_prot_N=("num_protonatable_nitrogens", "first"),
              num_unsat=("num_unsaturated_cc_bonds", "first"), heavy=("Heavy.Atoms", "first"),
              has_ester=("has_ester", "first"), method=("Experiment_method", "first"),
              bound=("value_is_bound", lambda s: int((s != "").any()))).reset_index()
    t["arm"] = which; t["clean"] = t.exp.isin(clean).astype(int)
    out.append(t.drop(columns=["nrow_unused"]))
T = pd.concat(out, ignore_index=True)
T.to_csv(p3lib.OUT + "/d02_recipes.csv.gz", index=False)
print(T.groupby("arm").agg(rows=("value", "size"), blocks=("block", "nunique"), labs=("lab", "nunique"), exps=("exp", "nunique"), lipids=("lipid", "nunique")))
print(T.groupby(["arm", "lab"]).agg(exps=("exp", "nunique"), blocks=("block", "nunique"), lipids=("lipid", "nunique"), rec=("value", "size")).to_string())
