"""H02: per-molecule basicity table for ALL live-corpus lipids (22,208 distinct IL_SMILES).
  * rule-based (additive) site pKas -> strongest site pKa1, 2nd/3rd, pH50 and mean charge Z(pH) (polyamine ensemble)
  * consensus basicity predictions (inputs/h5_basicity_columns.csv.gz, precomputed with MolGpKa and a QSAR model) joined by exact IL_SMILES (== 'canonical')
  * amine-architecture descriptors of the STRONGEST site (rule model's choice)
Output: outputs/cache/h02_mol_basicity.csv.gz, outputs/cache/h02_join_coverage.json
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import p3lib, h_pkalib as H
from rdkit import Chem

OUT = p3lib.OUT
# --- fit production model on the measured training compilation
tr = H.load_measured("combined_training_datasets_unique.sdf")
mdl = H.Additive(0.3).fit([H.site_features(r["mol"], r["site"], basicset=r["basicset"]) for r in tr], [r["pka"] for r in tr])

Ftr = [H.site_features(r["mol"], r["site"], basicset=r["basicset"]) for r in tr]
NZ = {}
for f in Ftr:
    for k, v in f.items():
        if v:
            NZ[k] = NZ.get(k, 0) + 1
smis = sorted(set(p3lib.both()["IL_SMILES"]) - {""})
h5 = pd.read_csv(os.path.join(p3lib.INPUTS, "h5_basicity_columns.csv.gz"))
h5 = h5.set_index("canonical")
cov = dict(n_live=len(smis), n_h5_exact=int(sum(s in h5.index for s in smis)))

CONST = {"imidazole": 6.9, "pyridine": 5.2, "amidine": 11.5, "guanidine": 12.5}
PAT = {k: Chem.MolFromSmarts(v) for k, v in dict(
    morpholine="[NX3;R]1CCOCC1", piperazine="[NX3;R]1CC[NX3;R]CC1", piperidine="[NX3;R]1CCCCC1",
    pyrrolidine="[NX3;R]1CCCC1", azepane="[NX3;R]1CCCCCC1", N_hydroxyethyl="[NX3][CH2][CH2][OX2H]",
    N_hydroxyalkyl_any="[NX3][CX4][CX4,CX4][CX4,#0][OX2H]").items() if v}
pat_morph = Chem.MolFromSmarts("[NX3]1CCOCC1"); pat_pip = Chem.MolFromSmarts("[NX3]1CC[NX3]CC1")
pat_pipd = Chem.MolFromSmarts("[NX3]1CCCCC1"); pat_pyr = Chem.MolFromSmarts("[NX3]1CCCC1")
pat_aze = Chem.MolFromSmarts("[NX3]1CCCCCC1")
pat_hydroxyethyl = Chem.MolFromSmarts("[NX3][CH2][CH2][OX2H]")
pat_ester_c = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]"); pat_amide_c = Chem.MolFromSmarts("[CX3](=O)[NX3]")
pat_oh = Chem.MolFromSmarts("[OX2H][CX4]")
pat_quat = H.QUAT; pat_imz_cat = H.IMIDAZOLIUM

rows = []
for s in smis:
    m0 = Chem.MolFromSmiles(s)
    r = dict(IL_SMILES=s, h02_parsed=int(m0 is not None))
    if m0 is None:
        rows.append(r); continue
    m = H.neutral(m0)
    dm = Chem.GetDistanceMatrix(m)
    bs = H.basic_sites(m)
    aminesites = {k for k, v in bs.items() if v == "amine" or v == "amidine"}
    cats = [H.atom_cat(m, a) if True else None for a in m.GetAtoms()]
    m._basicset = aminesites
    cats = [H.atom_cat(m, a) for a in m.GetAtoms()]
    sites = []
    for i, kind in bs.items():
        if kind == "amine":
            f = H.site_features(m, i, dm=dm, basicset=aminesites, cats=cats)
            p = float(np.clip(mdl.predict([f])[0], 3.0, 11.5))
            sup = min([NZ.get(k, 0) for k, v in f.items() if v and not k.startswith("cls")] or [9999])
            sites.append((i, kind, p, f, sup))
        else:
            sites.append((i, kind, CONST[kind], None, 9999))
    sites.sort(key=lambda t: -t[2])
    r["n_sites"] = len(sites)
    r["n_amine_sites"] = sum(1 for t in sites if t[1] == "amine")
    r["n_nonamine_basic"] = sum(1 for t in sites if t[1] != "amine")
    r["n_quat_rule"] = len(m0.GetSubstructMatches(pat_quat)); r["n_imidazolium"] = len(m0.GetSubstructMatches(pat_imz_cat))
    r["formal_charge_mol"] = int(sum(a.GetFormalCharge() for a in m0.GetAtoms()))
    if sites:
        pk = [t[2] for t in sites]
        r["pk1"], r["pk2"], r["pk3"] = (pk + [np.nan] * 3)[:3]
        r["pk_min"] = min(pk)
        r["pk_mean"] = float(np.mean(pk))
        idx = [t[0] for t in sites][:10]; pk10 = pk[:10]
        D = [[dm[a][b] for b in idx] for a in idx]
        e = H.ensemble(pk10, D)
        for k, v in e.items(): r["ens_" + k] = v
        e2 = H.ensemble(pk10, D, scale=0.5); r["ens_pH50_w05"] = e2["pH50"]; r["ens_Z7.4_w05"] = e2["Z7.4"]
        e3 = H.ensemble(pk10, D, scale=1.5); r["ens_pH50_w15"] = e3["pH50"]; r["ens_Z7.4_w15"] = e3["Z7.4"]
        r["n_sites_pk_gt7.4"] = sum(p > 7.4 for p in pk); r["n_sites_pk_gt6.5"] = sum(p > 6.5 for p in pk)
        r["n_sites_pk_gt5.5"] = sum(p > 5.5 for p in pk); r["n_sites_pk_lt6.5"] = sum(p < 6.5 for p in pk)
        r["pk_range"] = max(pk) - min(pk)
        r["top_support_min"] = sites[0][4]; r["top_lowsupport"] = int(sites[0][4] < 10)
        r["any_lowsupport"] = int(any(t[4] < 10 for t in sites))
        t0 = sites[0]; i0 = t0[0]; a0 = m.GetAtomWithIdx(i0)
        r["top_kind"] = t0[1]
        r["top_nsub"] = a0.GetDegree() if t0[1] == "amine" else np.nan
        r["top_in_ring"] = int(a0.IsInRing())
        ms = lambda p: any(i0 == t[0] for t in m.GetSubstructMatches(p))
        r["top_morpholine"] = int(ms(pat_morph)); r["top_piperazine"] = int(ms(pat_pip)); r["top_piperidine"] = int(ms(pat_pipd))
        r["top_pyrrolidine"] = int(ms(pat_pyr)); r["top_azepane"] = int(ms(pat_aze))
        r["top_hydroxyethyl"] = int(ms(pat_hydroxyethyl))
        r["top_n_methyl"] = int(sum(1 for x in a0.GetNeighbors() if x.GetSymbol() == "C" and x.GetDegree() == 1))
        ec = [t[0] for t in m.GetSubstructMatches(pat_ester_c)]; ac = [t[0] for t in m.GetSubstructMatches(pat_amide_c)]
        oh = [t[0] for t in m.GetSubstructMatches(pat_oh)]
        r["top_min_dist_ester"] = float(min(dm[i0][j] for j in ec)) if ec else np.nan
        r["top_min_dist_amide"] = float(min(dm[i0][j] for j in ac)) if ac else np.nan
        r["top_min_dist_OH"] = float(min(dm[i0][j] for j in oh)) if oh else np.nan
        # EWG within 3/4 bonds of the strongest site (carbonyl C of ester/amide)
        r["top_ester_le3"] = int(any(dm[i0][j] <= 3 for j in ec)); r["top_ester_le4"] = int(any(dm[i0][j] <= 4 for j in ec))
        r["top_amide_le4"] = int(any(dm[i0][j] <= 4 for j in ac)); r["top_OH_le3"] = int(any(dm[i0][j] <= 3 for j in oh))
        if t0[3] is not None:
            f0 = t0[3]
            r["top_O_ether_d3"] = f0.get("O_ether_d3", 0); r["top_ringhet_d3"] = f0.get("ring_het_d3", 0)
            r["top_shift_beta_hetero"] = float(sum(mdl.coef[mdl.names.index(k)] * v for k, v in f0.items()
                                                    if k in mdl.names and (k.endswith("_d3") or k.endswith("_d2")) and not k.startswith("C_")))
        # N-N spacing between the two strongest sites
        if len(sites) > 1:
            r["dist_top2_N"] = float(dm[sites[0][0]][sites[1][0]])
    rows.append(r)

t = pd.DataFrame(rows)
# H5 join
hc = ["basicity_molecular_consensus", "basicity_molecular_spread", "basicity_fragment_consensus", "basicity_fragment_spread",
      "molgpka_full_pka_max", "qsar_full_qsar_pka", "n_predictors_full", "flag_predictor_spread_gt1", "permanently_cationic",
      "site_class", "polyamine", "n_basic_N", "n_quat_N"]
hj = h5[hc].add_prefix("h5_")
t = t.merge(hj, left_on="IL_SMILES", right_index=True, how="left")
t["h5_has"] = t["h5_basicity_molecular_consensus"].notna().astype(int)
t.to_csv(os.path.join(OUT, "h02_mol_basicity.csv.gz"), index=False, compression="gzip")
cov["n_with_h5_consensus"] = int(t.h5_has.sum()); cov["n_no_sites_rule"] = int((t.n_sites.fillna(0) == 0).sum())
cov["n_perm_cation_rule"] = int(((t.n_quat_rule + t.n_imidazolium) > 0).sum())
cov["n_unparsed"] = int((t.h02_parsed == 0).sum())
cov["spearman_pk1_vs_h5"] = float(t[["pk1", "h5_basicity_molecular_consensus"]].dropna().corr("spearman").iloc[0, 1])
cov["spearman_pk1_vs_molgpka"] = float(t[["pk1", "h5_molgpka_full_pka_max"]].dropna().corr("spearman").iloc[0, 1])
cov["spearman_pk1_vs_qsar"] = float(t[["pk1", "h5_qsar_full_qsar_pka"]].dropna().corr("spearman").iloc[0, 1])
cov["spearman_molgpka_vs_qsar"] = float(t[["h5_molgpka_full_pka_max", "h5_qsar_full_qsar_pka"]].dropna().corr("spearman").iloc[0, 1])
cov["pk1_summary"] = t.pk1.describe().to_dict()
json.dump(cov, open(os.path.join(OUT, "h02_join_coverage.json"), "w"), indent=1)
print(json.dumps(cov, indent=1))
