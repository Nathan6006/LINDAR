"""I01: chemotype assignment. (a) library prefix of IL_name (per row), (c) interpretable structural class (per lipid).
(b) Butina is in i02_neighbors.py. Outputs:
  outputs/cache/i01_prefix_map.csv        (Experiment_ID, IL_name) -> token, fam_a key, label, headsig, rule
  outputs/cache/i01_lipid_class.csv.gz    IL_SMILES -> class_c (single, hierarchical), multi-label flags, head/tail map classes
  outputs/cache/i01_prefix_audit.csv      per experiment: n names, n tokens, rule used, example mapping
Family (a) = the library / amine-code prefix. Cross-experiment merge ONLY when the canonical IL_head_SMILES of the token is
identical (a structure check, not a name check): 'A306' (KW_2014/KH_2019/NC_2024) = '306' (DP_2024); '98' (AA_2008/KL_2010) etc.
Tokens without any head SMILES are namespaced by (lab, publication DOI) so 'A1' in two papers is never merged by name."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
import p3lib, p3meta, i_common as C
RDLogger.DisableLog("rdApp.*")

REF = [(r"^d?lin-?mc3-?dma$", "REF_DLin-MC3-DMA"), (r"^sm-?102$", "REF_SM-102"), (r"^alc-?0315$", "REF_ALC-0315"),
       (r"^c12-?200$", "REF_C12-200"), (r"^ckk-?e12$", "REF_cKK-E12"), (r"^kc2$", "REF_KC2"), (r"^l319$", "REF_L319")]
# explicit library-prefix rules for experiments whose rows carry no IL_head_name
RULES = {
    "AR_2025": r"^(AMG)\d+", "BL_2023b": r"^(A\d+)_", "FG_2026": r"^([A-Za-z]+)-\d+", "KC_2025": r"^(VN\d)", "KJ_2026": r"^(AT\d)",
    "MZ_2026": r"^(L\d)", "NG_2025": r"^([A-Z])-", "NG_2025_2": r"^([A-Z])-", "QG_2026": r"^(\d+)-", "SC_2026": r"^(A\d+)B", "SC_2026_2": r"^(A\d+)B",
    "XH_2024b": r"^(\d+)T", "YX_2026": r"^\((R3\(\d+\):\d+)", "YX_2026_2": r"^(A\d+)\+", "AH_2026": r"^(\d+)D", "AH_2026_2": r"^(\d+)D",
    "SD_2026": r"^([A-Z]+)-", "SX_2025": r"^(Lipid)-", "YX_2025": r"^(H?\d*A\d+)", "YZ_2025": r"^(.*?)F\w+$", "ZT_2026": r"^(C\d)", "XD_2025": r"^(E)\d+$",
    "EH_2026": r"^(.*)$", "QW_2026": r"^(.*)$", "SW_2025": r"^(A\d+)-", "JL_2026": r"^(.*)$", "WT_2026": r"^(.*)$", "GS_2025": r"^(Lipid)",
    "LS_2026": r"^(H\d+)-", "SY_2024": r"^(.*)$",
}


def token_of(exp, name, hname):
    low = name.strip().lower()
    for pat, lab in REF:
        if re.match(pat, low):
            return lab, "reference"
    if hname not in ("", "na"):
        return hname, "IL_head_name"
    if exp in RULES:
        m = re.match(RULES[exp], name)
        if m:
            return m.group(1), "regex:" + exp
    return name, "whole_name"


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m else ""


def build_prefix_map():
    d = C.all_rows()
    u = d.drop_duplicates(["Experiment_ID", "IL_name", "IL_SMILES"])[
        ["arm", "Experiment_ID", "lab", "Publication_DOI", "IL_name", "IL_SMILES", "IL_head_name", "IL_head_SMILES"]].copy()
    tk = [token_of(r.Experiment_ID, r.IL_name, r.IL_head_name) for r in u.itertuples()]
    u["token"] = [t[0] for t in tk]; u["rule"] = [t[1] for t in tk]
    cs = {s: canon(s) for s in u.IL_head_SMILES.unique()}
    u["headsig"] = u.IL_head_SMILES.map(cs)
    # fill headsig per (experiment, token) with the modal non-empty value
    modal = (u[u.headsig != ""].groupby(["Experiment_ID", "token"]).headsig.agg(lambda s: s.value_counts().index[0]))
    u["headsig_f"] = [modal.get((e, t), "") for e, t in zip(u.Experiment_ID, u.token)]
    u.loc[u.rule == "reference", "headsig_f"] = ""
    ns = np.where(u.Publication_DOI.fillna("") != "", u.lab + "|" + u.Publication_DOI.fillna(""), u.lab + "|" + u.Experiment_ID)
    u["fam_a"] = np.where(u.rule == "reference", u.token,
                          np.where(u.headsig_f != "", "H:" + u.headsig_f, "L:" + ns + ":" + u.token))
    return u


CLS_SM = {
    "bae": "[NX3;!$(N-C=O)][CH2][CH2][CX3](=O)[OX2][#6]",          # beta-amino ester (acrylate Michael adduct)
    "baa": "[NX3;!$(N-C=O)][CH2][CH2][CX3](=O)[NX3]",             # beta-amino amide (acrylamide adduct)
    "aminoalc": "[NX3;!$(N-C=O)][CH2][CH]([OH])[CH2][#6]",       # epoxide-opened amino alcohol
    "aminoalc2": "[NX3;!$(N-C=O)][CH2][CH]([OH])[CH]",
    "dilin": "C=CCC=C",                                          # skipped diene (linoleyl type)
    "sec_ester": "[CX4;H1]([CH2])([CH2])[OX2][CX3](=O)",           # branched secondary-alkyl ester (heptadecan-9-yl type)
    "alpha_aa": "[NX3;!$(N-C=O)][CX4;H1,H2][CX3](=O)[NX3,OX2]",   # amino acid amide/ester with a non-acylated N
    "ugi": "[CX3](=O)[NX3]([#6])[CX4;H1]([#6])[CX3](=O)[NX3]",    # Ugi-type N-acyl alpha-amino amide
    "peptide": "[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)",
    "siloxane": "[Si]", "disulfide": "SS", "thioether": "[SX2;!$(S-S)]([#6])[#6]", "carbonate": "O=C(O[#6])O[#6]",
    "cholest": "C1CCC2C(C1)CCC1C2CCC2CCCC12", "aryl": "a", "alkyne": "C#C", "retinoid": "C=CC(C)=CC=CC(C)=C",
}
CSM = {k: Chem.MolFromSmarts(v) for k, v in CLS_SM.items()}


def classify(smi, f):
    m = Chem.MolFromSmiles(smi)
    h = {k: len(m.GetSubstructMatches(p)) for k, p in CSM.items()}
    nb = f["n_basic_N"]; fl = {}
    fl.update(h)
    # hierarchical single class (first match wins); order = most specific chemistry first
    if h["disulfide"] > 0: c = "disulfide"
    elif h["siloxane"] > 0: c = "siloxane"
    elif h["retinoid"] > 0: c = "retinoid_tail"
    elif h["cholest"] > 0: c = "sterol_conjugate"
    elif h["ugi"] > 0: c = "Ugi_acyl_aminoamide"
    elif h["peptide"] > 0 or h["alpha_aa"] > 0: c = "amino_acid_peptide"
    elif h["dilin"] >= 2 and f["n_ester"] == 0: c = "DLin_type"
    elif h["dilin"] >= 1 and f["n_ester"] >= 1 and h["bae"] == 0: c = "DLin_type"
    elif h["bae"] >= 1 and nb >= 3: c = "polyamine_bAE"
    elif h["bae"] >= 1 or h["baa"] >= 1: c = "bAE_bAA_michael"
    elif (h["aminoalc"] + h["aminoalc2"]) >= 2 and f["n_ester"] == 0: c = "aminoalcohol_epoxide"
    elif f["n_ester"] >= 2 and f["tail_branched"] == 1 and nb <= 2 and f["is_cyclic_amine_head"] == 0: c = "branched_ester_SM102like"
    elif f["n_ester"] >= 2 and nb <= 2 and f["is_cyclic_amine_head"] == 0 and f["n_tails"] >= 2: c = "diester_linear_tail"
    elif f["is_cyclic_amine_head"] == 1: c = "cyclic_amine_other"
    elif nb >= 4: c = "polyamine_dendrimer_like"
    elif f["n_amide"] >= 2: c = "amide_rich_other"
    elif nb >= 1 and f["n_ester"] == 0: c = "amine_no_ester_other"
    else: c = "other"
    return c, fl


def map_classes(f):
    """head class x tail type for the interpretable dark-matter map."""
    nb = f["n_basic_N"]
    head = ("0N" if nb == 0 else "1N" if nb == 1 else "2N" if nb == 2 else "3N" if nb == 3 else "4+N")
    head += "_ring" if f["is_cyclic_amine_head"] else "_acyc"
    head += "_OH" if f["n_hydroxyl"] > 0 else ""
    arms = f["n_tail_arms6"]
    t = ("no_tail" if f["has_tail"] == 0 else "1arm" if arms <= 1 else "2arm" if arms == 2 else "3arm" if arms == 3 else "4+arm")
    t += "_unsat" if f["tail_dbl_total"] > 0 else "_sat"
    t += "_br" if f["tail_branched"] else ""
    t += "_ester" if f["n_ester"] > 0 else ""
    return head, t


if __name__ == "__main__":
    u = build_prefix_map()
    u[["arm", "Experiment_ID", "lab", "IL_name", "IL_SMILES", "token", "rule", "headsig_f", "fam_a"]].to_csv(
        os.path.join(C.R, "i01_prefix_map.csv"), index=False)
    # audit per experiment
    au = u.groupby("Experiment_ID").agg(arm=("arm", "first"), lab=("lab", "first"), n_names=("IL_name", "nunique"), n_tokens=("token", "nunique"),
                                        n_fam_a=("fam_a", "nunique"), rule=("rule", lambda s: s.value_counts().index[0]),
                                        example=("IL_name", lambda s: " | ".join(s.drop_duplicates().head(3)))).reset_index()
    ex2 = u.drop_duplicates(["Experiment_ID", "token"]).groupby("Experiment_ID").token.apply(lambda s: ",".join(s.head(4)))
    au["example_tokens"] = au.Experiment_ID.map(ex2)
    au.to_csv(os.path.join(C.R, "i01_prefix_audit.csv"), index=False)
    print(au.to_string())
    # lipid-level structural classes
    ft = p3meta.feat_table().set_index("IL_SMILES")
    smis = sorted(set(C.all_rows().IL_SMILES))
    out = []
    for s in smis:
        f = ft.loc[s].to_dict()
        c, fl = classify(s, f)
        hd, tl = map_classes(f)
        r = dict(IL_SMILES=s, class_c=c, head_class=hd, tail_type=tl); r.update({"sm_" + k: v for k, v in fl.items()})
        out.append(r)
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(C.R, "i01_lipid_class.csv.gz"), index=False, compression="gzip")
    print(o.class_c.value_counts().to_string())
    print(o.head_class.nunique(), o.tail_type.nunique())
