"""Q02: head slots for every distinct lipid. Output outputs/cache/q02_slots.csv.gz (one row per (lipid, head slot)):
IL_SMILES, kind, cls, link, core_key, head_key, n_head, n_sites_total, attach mode, d_carbonyl (bonds N->nearest C=O C), n_OH_le3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd
from rdkit import Chem
import q_common as q, p3lib

CO = Chem.MolFromSmarts("[CX3]=O")
OH = Chem.MolFromSmarts("[OX2H]")


def work(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return []
    sl = q.slots(m)
    n_sites = len([x for x in q.amine_sites(m) if x["kind"] != "quat"])
    dm = Chem.GetDistanceMatrix(m)
    co = [x[0] for x in m.GetSubstructMatches(CO)]
    oh = [x[0] for x in m.GetSubstructMatches(OH)]
    out = []
    for i, x in enumerate(sl):
        k = q.slot_keys(m, x)
        if k is None:
            continue
        n = x["n"]
        dco = min([int(dm[n][c]) for c in co if c not in x["head"]], default=-1)
        noh = sum(1 for o in oh if dm[n][o] <= 3 and o not in x["head"])
        am = q.attach_mode(m, n, x["site"].get("ring")) if x["kind"] == "term" else "-"
        out.append(dict(IL_SMILES=s, slot=i, kind=x["kind"], cls=x["cls"], link=x["link"], core_key=k[0], head_key=k[1],
                        n_head=k[2], n_sites_total=n_sites, attach=am, d_carbonyl=dco, n_OH_le3=noh))
    return out


if __name__ == "__main__":
    smis = sorted(set(p3lib.load("vitro").IL_SMILES) | set(p3lib.load("vivo").IL_SMILES))
    smis = [s for s in smis if s]
    with Pool(int(os.environ.get("P3_NPROC", "8"))) as p:
        res = p.map(work, smis, chunksize=200)
    df = pd.DataFrame([r for x in res for r in x])
    df.to_csv(os.path.join(p3lib.OUT, "q02_slots.csv.gz"), index=False)
    print(len(smis), "lipids;", df.IL_SMILES.nunique(), "with >=1 slot;", len(df), "slots")
    print(df.kind.value_counts().to_dict())
    print(df.cls.value_counts().head(40).to_string())
