"""Corpus description numbers (paper section 2.1). Run from the repository root:  python3 -I results/00_corpus/scripts/corpus.py  ->  results/00_corpus/outputs/corpus.json
Inputs: data/data_vitro.csv, data/data_vivo.csv, data/Original_LNPDB.csv. Definitions follow results/figures/scripts/fig1_study_design.py
(LNP = IL_SMILES + HL/CHL/PEG/fifth-component SMILES and molar ratios, blank counted as a value; gene editing = Cargo_type in GENE_EDIT).
Experiment year = the 4-digit suffix of Experiment_ID (INITIALS_YEAR). 'Experiment-arm entry' = one Experiment_ID within one arm (an experiment measured in both arms has two).
LNPDB overlap: PMID match against Original_LNPDB.csv after the two upstream PMID corrections (SB_2024 29786478 -> 38779592, JW_2024 37985700 -> 39658727)."""
import hashlib, json, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parents[1] / "outputs"; OUT.mkdir(exist_ok=True)
cols = lambda a: pd.read_csv(ROOT / "data" / f"data_{a}.csv", low_memory=False, dtype=str, keep_default_na=False)
D = {a: cols(a) for a in ("vitro", "vivo")}; A = pd.concat([D["vitro"].assign(arm="vitro"), D["vivo"].assign(arm="vivo")])
M = A.groupby(["Experiment_ID", "arm"], sort=False).agg(n_rows=("LNP_ID", "size"), Publication_PMID=("Publication_PMID", "first")).reset_index().rename(columns={"arm": "corpus"})   # one entry per experiment and arm
res = {"corpus_sha256": {a: hashlib.sha256((ROOT / "data" / f"data_{a}.csv").read_bytes()).hexdigest() for a in D}}
COMP = ["IL_SMILES", "IL_molratio", "HL_SMILES", "HL_molratio", "CHL_SMILES", "CHL_molratio", "PEG_SMILES", "PEG_molratio", "fifthcomponent_SMILES", "fifthcomponent_molratio"]
assert all(c in A for c in COMP), [c for c in COMP if c not in A]
res["size"] = {"rows": len(A), "vitro": len(D["vitro"]), "vivo": len(D["vivo"]), "columns": A.shape[1] - 1, "experiments": A.Experiment_ID.nunique(), "publications": A.Publication_PMID.nunique(), "labs": A.lab.nunique(),
               "unique_lipids": A.IL_SMILES.nunique(), "unique_lnps": len({tuple(r) for r in A[COMP].to_numpy()}), "experiment_arm_entries": len(M)}
# concentration across labs
lipids_by_lab = A.groupby("lab").IL_SMILES.apply(set).map(len).sort_values(ascending=False); top3 = list(lipids_by_lab.index[:3])
res["labs"] = {"top3_labs": top3, "top3_share_of_unique_lipids": A[A.lab.isin(top3)].IL_SMILES.nunique() / A.IL_SMILES.nunique(),
               "labs_with_one_publication": int((A.groupby("lab").Publication_PMID.nunique() == 1).sum())}
pm = M.drop_duplicates("Experiment_ID"); epp = pm.groupby("Publication_PMID").Experiment_ID.nunique()
res["experiments_per_publication"] = {"median": float(epp.median()), "max": int(epp.max())}
yr = M.Experiment_ID.str.extract(r"_(\d{4})")[0].astype(int)
res["recent_2023_2026"] = {"experiment_arm_entries": [int((yr >= 2023).sum()), len(M)], "unique_experiments": [int(M[yr >= 2023].Experiment_ID.nunique()), int(M.Experiment_ID.nunique())], "year_range": [int(yr.min()), int(yr.max())]}
res["experiment_size"] = {"min": int(M.n_rows.min()), "max": int(M.n_rows.max()), "median_by_arm": M.groupby("corpus").n_rows.median().to_dict()}
GE = {"base_editor", "Cas9_RNP", "Cas9_mRNA_TTR_sgRNA"}
cg = {}
for a, d in D.items():
    cls = d.Cargo.where(~d.Cargo_type.isin(GE), "Gene editing"); cg[a] = {"mRNA_share": float((cls == "mRNA").mean()), "mRNA_share_by_Cargo_column_only": float((d.Cargo == "mRNA").mean()), "gene_editing_rows": int(d.Cargo_type.isin(GE).sum())}
res["cargo"] = cg; res["in_vitro_HeLa_row_share"] = float((D["vitro"].Model_type == "HeLa").mean())
# overlap with upstream LNPDB (PMID match with the two corrections); unit = publication
O = pd.read_csv(ROOT / "data" / "Original_LNPDB.csv", low_memory=False, usecols=["Publication_PMID", "Experiment_ID"])
old = set(O.Publication_PMID.dropna().astype(int)) | {38779592, 39658727}; A["p"] = A.Publication_PMID.astype(int); isold = A.p.isin(old)
res["vs_lnpdb"] = {"lnpdb_pmids_original": int(O.Publication_PMID.nunique()), "lnpdb_rows_with_blank_pmid": int(O.Publication_PMID.isna().sum()), "lnpdb_sources_incl_blank_pmid_vendor": int(O.Experiment_ID.nunique()),
    "carried_over_publications": int(A[isold].p.nunique()), "new_publications": int(A[~isold].p.nunique()), "new_measurements": int((~isold).sum()),
    "new_lipids_not_in_carried_over_rows": len(set(A[~isold].IL_SMILES) - set(A[isold].IL_SMILES)), "new_lipids_not_in_Original_LNPDB_smiles": len(set(A[~isold].IL_SMILES) - set(pd.read_csv(ROOT / "data" / "Original_LNPDB.csv", low_memory=False, usecols=["IL_SMILES"]).IL_SMILES))}
nd = A.groupby("arm").value_normalization_unit.value_counts().to_dict(); res["value_normalization_unit"] = {f"{a}|{u}": int(n) for (a, u), n in nd.items()}
res["rows_nondefault_normalization"] = int((A.value_normalization_unit != "experiment").sum())
json.dump(res, open(OUT / "corpus.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
