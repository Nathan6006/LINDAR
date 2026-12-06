"""Stream N: rule features per lipid. SMARTS defined HERE (own implementation, RDKit 2025.9.6).
Tail-domain features (tail_total_C, n_tails, tail_mean_len, tail_branched, tail_dbl_total, head_heavy,
tail_C_frac, has_tail) are read from the shared outputs/cache/mol_features.csv.gz (p3feat.chains definition);
pKa = h5_basicity_molecular_consensus from outputs/cache/h02_mol_basicity.csv.gz (consensus predictions joined by h02).
Output: outputs/cache/n_features.csv.gz (one row per IL_SMILES).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib, p3meta

NOCONJ = "!$(N-[#6,#16,#15]=[O,S,N]);!$(N-[SX4]);!$(N-a);!$(N-[N,O,S]);!$(N-[CX3]=[CX3])"
SMA = {  # name: (smarts, atom_index_to_count_unique)
 "n_ester":     ("[#6][CX3](=O)[OX2][#6]", 1),
 "n_amide":     ("[#6][CX3](=O)[NX3]", 1),
 "n_carbonate": ("[OX2][CX3](=O)[OX2]", 1),
 "n_disulfide": ("[SX2][SX2]", 0),
 "n_hydroxyl":  ("[OX2H][CX4]", 0),
 "n_N_hydroxyethyl": ("[NX3;!$(N-[CX3]=[O,S,N])][CX4][CX4][OX2H]", 0),
 "n_basic":     (f"[NX3;{NOCONJ}]", 0),
 "n_tert":      (f"[NX3;H0;{NOCONJ}]", 0),
 "n_ring_basic": (f"[NX3;R;{NOCONJ}]", 0),
 "n_piperazine": ("[NX3;!$(N-[CX3]=O)]1[CX4][CX4][NX3][CX4][CX4]1", 0),
 "n_morpholine": ("[NX3;!$(N-[CX3]=O)]1[CX4][CX4][OX2][CX4][CX4]1", 0),
 "n_NMe2":      (f"[CH3][NX3;H0;{NOCONJ}][CH3]", 1),
 "n_NMe":       (f"[CH3][NX3;{NOCONJ}]", 1),
 "n_bAE":       ("[NX3;!$(N-[CX3]=O)][CH2][CH2][CX3](=O)[OX2][#6]", 0),
 "n_bAA":       ("[NX3;!$(N-[CX3]=O)][CH2][CH2][CX3](=O)[NX3]", 0),
 "n_aminoalcohol": ("[NX3;!$(N-[CX3]=O)][CH2][CH]([OX2H])[CH2][CX4]", 0),
 "n_diene":     ("[CX3]=[CX3][CX4][CX3]=[CX3]", 0),
}
PAT = {k: (Chem.MolFromSmarts(s), i) for k, (s, i) in SMA.items()}
for k, (p, i) in PAT.items():
    assert p is not None, k

def build():
    ft = p3meta.feat_table().set_index("IL_SMILES")
    h = pd.read_csv(os.path.join(p3lib.OUT, "h02_mol_basicity.csv.gz")).set_index("IL_SMILES")
    rows = []
    for smi in ft.index:
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        r = {"IL_SMILES": smi}
        for k, (p, i) in PAT.items():
            r[k] = len({mt[i] for mt in m.GetSubstructMatches(p)})
        rows.append(r)
    f = pd.DataFrame(rows).set_index("IL_SMILES")
    use = ["n_tails", "tail_total_C", "tail_mean_len", "tail_branched", "tail_dbl_total", "head_heavy", "tail_C_frac", "has_tail", "heavy"]
    f = f.join(ft[use])
    f["pKa_h5"] = h["h5_basicity_molecular_consensus"].reindex(f.index)
    f["perm_cation"] = ((h.n_quat_rule.fillna(0) + h.n_imidazolium.fillna(0)) > 0).astype(int).reindex(f.index)
    return f.reset_index()

if __name__ == "__main__":
    f = build()
    f.to_csv(os.path.join(p3lib.OUT, "n_features.csv.gz"), index=False, compression="gzip")
    print(f.shape)
    print(f.describe().T[["count", "mean", "min", "50%", "max"]].round(2).to_string())
