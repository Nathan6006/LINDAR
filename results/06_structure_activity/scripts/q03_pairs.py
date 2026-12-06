"""Q03: head-swap pairs. Two lipids form a pair when (i) measured in the same block (eblock) with the same recipe key,
(ii) they have a head slot with IDENTICAL core key (everything except the head, same attachment atom) and different head.
Delta = value(hi class) - value(lo class), classes ordered alphabetically (so Delta>0 means 'hi' better).
Outputs outputs/cache/q03_pairs_<arm>.csv.gz (pair level), outputs/cache/q03_scaffold_<arm>.csv.gz (one row per block x classpair x core)."""
import os, sys, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import e_common as ec, p3lib, q_common as q

R = p3lib.OUT
S = pd.read_csv(os.path.join(R, "q02_slots.csv.gz"))
S = S[S.kind.isin(["term", "coreR"])]
by_smi = {k: g for k, g in S.groupby("IL_SMILES")}
CLEAN = set(p3lib.audited_clean_experiments())
REC = ["HL_name", "HL_molratio", "CHL_name", "CHL_molratio", "PEG_name", "PEG_molratio", "IL_molratio",
       "fifthcomponent_name", "fifthcomponent_molratio", "cargo", "Dose_ug_nucleicacid"]


def build(arm):
    d = ec.rows(arm)
    d = d[d.IL_SMILES.isin(by_smi.keys())].copy()
    for c in ("HL_molratio", "CHL_molratio", "PEG_molratio", "IL_molratio", "fifthcomponent_molratio", "Dose_ug_nucleicacid"):
        d[c] = d[c].round(1 if c != "Dose_ug_nucleicacid" else 3).astype(str)
    d["rec"] = d[REC].astype(str).agg("|".join, axis=1)
    g = d.groupby(["eblock", "rec", "IL_SMILES"], sort=False)
    t = g.agg(value=("Experiment_value", "median"), nrow=("Experiment_value", "size"), lab=("lab", "first"), exp=("Experiment_ID", "first"),
              caveat=("caveat", "max"), assumed=("structure_assumed", lambda x: float((x == "1").mean())),
              chem=("design_axis", lambda x: float((x == "chemistry").mean())), model=("Model_type", "first"),
              target=("Model_target", "first"), cargo=("cargo", "first"), il_name=("IL_name", "first"),
              dose=("Dose_ug_nucleicacid", "first"), hl=("HL_name", "first")).reset_index()
    return t


def pairs_for(t, arm):
    out = []
    for (eb, rec), g in t.groupby(["eblock", "rec"], sort=False):
        if len(g) < 2:
            continue
        idx = {}
        for r in g.itertuples(index=False):
            for sl in by_smi[r.IL_SMILES].itertuples(index=False):
                idx.setdefault(sl.core_key, []).append((r, sl))
        for ck, lst in idx.items():
            if len(lst) < 2:
                continue
            for (ra, sa), (rb, sb) in itertools.combinations(lst, 2):
                if ra.IL_SMILES == rb.IL_SMILES or sa.head_key == sb.head_key:
                    continue
                if sa.kind != sb.kind:
                    continue
                if (sa.cls, sa.head_key) > (sb.cls, sb.head_key):
                    ra, sa, rb, sb = rb, sb, ra, sa
                out.append((arm, eb, rec, ra.lab, ra.exp, ra.model, ra.target, ra.cargo, ra.il_name, rb.il_name, ra.IL_SMILES, rb.IL_SMILES,
                            sa.kind, sa.cls, sb.cls, sa.link, sb.link, sa.head_key, sb.head_key, ck, sa.n_head, sb.n_head,
                            sa.attach, sb.attach, sa.d_carbonyl, sb.d_carbonyl, sa.n_sites_total, sb.n_sites_total,
                            ra.value, rb.value, ra.caveat or rb.caveat, max(ra.assumed, rb.assumed), min(ra.chem, rb.chem), ra.dose, ra.hl))
    cols = ["arm", "eblock", "rec", "lab", "exp", "model", "target", "cargo", "name_lo", "name_hi", "smi_lo", "smi_hi", "kind", "cls_lo", "cls_hi",
            "link_lo", "link_hi", "head_lo", "head_hi", "core_key", "nh_lo", "nh_hi", "attach_lo", "attach_hi", "dco_lo", "dco_hi",
            "nsites_lo", "nsites_hi", "v_lo", "v_hi", "caveat", "assumed", "chem", "dose", "hl"]
    df = pd.DataFrame(out, columns=cols)
    df["delta"] = df.v_hi - df.v_lo
    df["clean"] = df.exp.isin(CLEAN)
    return df


if __name__ == "__main__":
    for arm in ("vitro", "vivo"):
        t = build(arm)
        print(arm, "items", len(t), "blocks", t.eblock.nunique())
        df = pairs_for(t, arm)
        print(arm, "pairs", len(df), "classpairs", df.groupby(["cls_lo", "cls_hi"]).ngroups, "labs", df.lab.nunique(), "exps", df.exp.nunique())
        df.to_csv(os.path.join(R, f"q03_pairs_{arm}.csv.gz"), index=False)
        t.to_csv(os.path.join(R, f"q03_items_{arm}.csv.gz"), index=False)
