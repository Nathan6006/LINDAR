"""Section 2 (provenance recoverable from structure), LIVE corpus. Step 1: tables + fingerprints + clusters. python3 -I prep.py
Corpus: data/data_vitro.csv, data/data_vivo.csv (sha256 of both files written to outputs/corpus_hashes.json).
Featurization pinned: Morgan radius 2, 2048 bits, COUNTS. Butina (never Murcko) at Tanimoto 0.6 / 0.7 on count ECFP4."""
import csv, hashlib, json, os, sys, time
import numpy as np
from multiprocessing import Pool
from rdkit import Chem, DataStructs
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
from rdkit.Chem import rdFingerprintGenerator
csv.field_size_limit(1 << 28)
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
OUT = os.path.join(ROOT, 'results', '01_provenance', 'outputs'); C = os.path.join(OUT, 'cache'); R = OUT; os.makedirs(C, exist_ok=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
hashes = {a: sha(os.path.join(ROOT, 'data', f'data_{a}.csv')) for a in ('vitro', 'vivo')}
json.dump(hashes, open(os.path.join(R, 'corpus_hashes.json'), 'w'), indent=1)
rows = []
for a in ('vitro', 'vivo'):
    for r in csv.DictReader(open(os.path.join(ROOT, 'data', f'data_{a}.csv'))):
        r['_arm'] = a; rows.append(r)
ils = sorted({r['IL_SMILES'] for r in rows})
print('rows', len(rows), 'unique IL_SMILES', len(ils), flush=True)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
canon, ikey, conn, fp = {}, {}, {}, np.zeros((len(ils), 2048), dtype=np.uint8)
for i, s in enumerate(ils):
    m = Chem.MolFromSmiles(s); assert m is not None, s
    canon[s] = Chem.MolToSmiles(m)
    k = Chem.MolToInchiKey(m); ikey[s] = k; conn[s] = k[:14] if k else 'NOINCHI_' + s
    fp[i] = np.minimum(gen.GetCountFingerprintAsNumPy(m), 255)
assert len(set(canon.values())) == len(ils), 'IL_SMILES not canonical-unique'
np.save(os.path.join(C, 'il_fp.npy'), fp)
json.dump({'ils': ils, 'conn': [conn[s] for s in ils], 'inchikey': [ikey[s] for s in ils]}, open(os.path.join(C, 'il_index.json'), 'w'))
print('fingerprints + inchikeys done', flush=True)
# Butina on count-ECFP4 over all unique lipids (both arms); RDKit sparse count vectors, Tanimoto = sum min / sum max
vecs = [gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in ils]
def neigh(args):
    lo, hi = args; out = {}
    for i in range(lo, hi):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(vecs[i], vecs))
        for th in (0.6, 0.7):
            out.setdefault(th, []).append(np.nonzero(sims >= th)[0].astype(np.int32))
    return lo, out
if __name__ == '__main__':
    t = time.time(); n = len(ils); chunks = [(i, min(i + 250, n)) for i in range(0, n, 250)]
    nb = {0.6: [None] * n, 0.7: [None] * n}
    with Pool(8) as p:
        for lo, out in p.imap_unordered(neigh, chunks):
            for th in (0.6, 0.7):
                for j, a in enumerate(out[th]): nb[th][lo + j] = a
    print('neighbour lists', round(time.time() - t), 's', flush=True)
    for th in (0.6, 0.7):
        lst = nb[th]; order = sorted(range(n), key=lambda i: (-len(lst[i]), i)); assigned = np.full(n, -1, dtype=np.int32); cid = 0
        for i in order:
            if assigned[i] >= 0: continue
            mem = [j for j in lst[i] if assigned[j] < 0]
            for j in mem: assigned[j] = cid
            cid += 1
        np.save(os.path.join(C, f'butina_{int(th*100)}.npy'), assigned)
        print('butina', th, 'clusters', cid, 'singletons', int((np.bincount(assigned) == 1).sum()), flush=True)
