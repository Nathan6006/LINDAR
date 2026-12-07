# H5 stage 2c. A third, deliberately different predictor: a site-local QSAR trained
# on MEASURED pKa. Training data are the basic sites of the Baltruschat & Czodrowski
# 2020 compilation (F1000Research 9:113) that ships with pkasolver v0.3, with the
# ionisation site given per molecule by the `marvin_atom` index. Held out entirely:
# the Novartis (280) and AvLiLuMoVe (123) files, which that paper marks as not in
# the training data.
# Why a third model at all: MolGpKa and pkasolver are both message-passing networks
# pretrained on COMPUTED labels, so their errors are correlated. A descriptor model
# fitted directly on measured values has a different bias, and its cross-validated
# error on measured data is the only error bar in this stage that is measured rather
# than quoted.
import json, os, sys
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors, rdmolops
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h5_01_chem import classify, nsub, BASIC, PRIOR

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('PKA_WORK', os.path.join(HERE, '..', 'outputs', 'pka_model')) + '/'
os.makedirs(RES, exist_ok=True)
BALT = os.path.join(HERE, '..', 'inputs', 'pka_training') + '/'   # Baltruschat and Czodrowski 2020 sets (MIT licence in LICENSE.md)
NBITS = 1024
SEED = 42
ELEMS = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']


def neutralise(mol):
    """Uncharge in place-equivalent; atom indices are preserved, which the site
    index depends on. Returns None if the operation changes the atom count."""
    n = mol.GetNumAtoms()
    try:
        m = rdMolStandardize.Uncharger().uncharge(mol)
    except Exception:
        return None
    if m is None or m.GetNumAtoms() != n:
        return None
    return m


def featurise(mol, site):
    """Site-local features. Everything is measured from `site` outward, so the
    long tails a lipid carries beyond 4 bonds cannot enter except through the
    three whole-molecule terms at the end (which are reported separately so their
    contribution can be checked)."""
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    fp = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=NBITS, fromAtoms=[site])
    v = np.zeros(NBITS, dtype=np.float32)
    for k, c in fp.GetNonzeroElements().items():
        v[k] = c
    a = mol.GetAtomWithIdx(site)
    dm = rdmolops.GetDistanceMatrix(mol)
    d = dm[site]
    try:
        AllChem.ComputeGasteigerCharges(mol)
        gq = float(a.GetDoubleProp('_GasteigerCharge'))
        gnb = float(np.nansum([float(mol.GetAtomWithIdx(int(j)).GetDoubleProp('_GasteigerCharge'))
                               for j in np.where((d > 0) & (d <= 2))[0]]))
    except Exception:
        gq, gnb = 0.0, 0.0
    if not np.isfinite(gq):
        gq = 0.0
    if not np.isfinite(gnb):
        gnb = 0.0
    loc = [a.GetDegree(), a.GetTotalNumHs(), int(a.GetIsAromatic()),
           int(a.IsInRing()), int(a.IsInRingSize(5)), int(a.IsInRingSize(6)),
           gq, gnb]
    # element and feature counts in shells 1..4 bonds from the site
    for shell in (1, 2, 3, 4):
        idx = np.where(d == shell)[0]
        ats = [mol.GetAtomWithIdx(int(j)) for j in idx]
        loc.append(len(ats))
        for e in ELEMS:
            loc.append(sum(1 for x in ats if x.GetSymbol() == e))
        loc.append(sum(1 for x in ats if x.GetIsAromatic()))
        loc.append(sum(1 for x in ats if x.GetSymbol() == 'C'
                       and any(b.GetBondTypeAsDouble() >= 2 for b in x.GetBonds())))
    # electron-withdrawing group counts within 3 and 4 bonds
    for cut in (3, 4):
        near = set(int(j) for j in np.where((d > 0) & (d <= cut))[0])
        ew = 0
        for b in mol.GetBonds():
            i, j = b.GetBeginAtom(), b.GetEndAtom()
            if (i.GetIdx() in near or j.GetIdx() in near) and b.GetBondTypeAsDouble() >= 2:
                if {i.GetSymbol(), j.GetSymbol()} & {'O', 'N', 'S'}:
                    ew += 1
        loc.append(ew)
    cl = classify(mol)
    nb = sum(1 for k2, vv in cl.items() if vv in BASIC)
    glob = [PRIOR.get(cl.get(site, 'other_N'), 0.0), nb,
            mol.GetNumHeavyAtoms(), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol)]
    return np.concatenate([v, np.asarray(loc, float), np.asarray(glob, float)])


def read_sdf(path, basic_only=True):
    out = []
    for m in Chem.SDMolSupplier(path):
        if m is None:
            continue
        p = m.GetPropsAsDict()
        if basic_only and p.get('marvin_pKa_type') != 'basic':
            continue
        try:
            site = int(p['marvin_atom'])
        except Exception:
            continue
        if site >= m.GetNumAtoms() or m.GetAtomWithIdx(site).GetSymbol() != 'N':
            continue
        mm = neutralise(m)
        if mm is None:
            continue
        out.append((mm, site, float(p['pKa']), Chem.MolToSmiles(mm)))
    return out


def build(rows):
    X, y, smi = [], [], []
    for m, s, p, c in rows:
        f = featurise(m, s)
        if f is None:
            continue
        X.append(f); y.append(p); smi.append(c)
    return np.vstack(X), np.asarray(y), smi


def main():
    tr = read_sdf(BALT + 'combined_training_datasets_unique.sdf')
    ex1 = read_sdf(BALT + 'novartis_cleaned_mono_unique_notraindata.sdf')
    ex2 = read_sdf(BALT + 'AvLiLuMoVe_cleaned_mono_unique_notraindata.sdf')
    Xtr, ytr, smitr = build(tr)
    Xe1, ye1, _ = build(ex1)
    Xe2, ye2, _ = build(ex2)
    print('train', Xtr.shape, 'novartis', Xe1.shape, 'avlilumove', Xe2.shape, flush=True)

    # 5-fold CV on the training set
    kf = KFold(5, shuffle=True, random_state=SEED)
    pred = np.zeros_like(ytr)
    for tri, tei in kf.split(Xtr):
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  random_state=SEED, n_jobs=1)
        m.fit(Xtr[tri], ytr[tri])
        pred[tei] = m.predict(Xtr[tei])
    from scipy import stats
    cv = dict(n=int(len(ytr)),
              mae=float(np.mean(np.abs(pred - ytr))),
              rmse=float(np.sqrt(np.mean((pred - ytr) ** 2))),
              r=float(np.corrcoef(pred, ytr)[0, 1]),
              spearman=float(stats.spearmanr(pred, ytr).statistic))
    print('CV', cv, flush=True)

    full = RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=1).fit(Xtr, ytr)
    ext = {}
    for name, X, y in (('novartis', Xe1, ye1), ('avlilumove', Xe2, ye2)):
        p = full.predict(X)
        ext[name] = dict(n=int(len(y)), mae=float(np.mean(np.abs(p - y))),
                         rmse=float(np.sqrt(np.mean((p - y) ** 2))),
                         r=float(np.corrcoef(p, y)[0, 1]),
                         spearman=float(stats.spearmanr(p, y).statistic))
        pd.DataFrame(dict(smiles=[c for _, _, _, c in (ex1 if name == 'novartis' else ex2)][:len(y)],
                          exp_pka=y, qsar=p)).to_csv(RES + f'h5_qsar_ext_{name}.csv', index=False)
    print('EXT', ext, flush=True)
    json.dump(dict(cv=cv, external=ext, n_features=int(Xtr.shape[1]), seed=SEED),
              open(RES + 'h5_04_qsar.json', 'w'), indent=1)

    if '--eval-only' in sys.argv:        # training, 5-fold CV and the two held-out sets only (the numbers in Methods 4.7)
        return

    # ---- apply to the lipid corpus: fragments, then whole molecules
    sites = pd.read_csv(RES + 'h5_sites.csv')
    # fragments: re-pick the site inside the fragment with the same rules
    fr = sorted(sites.frag_r3.dropna().unique())
    rows = []
    for s in fr:
        m = Chem.MolFromSmiles(s)
        rec = dict(smiles=s, status='no_site')
        if m is not None:
            cl = classify(m)
            b = [(i, v) for i, v in cl.items() if v in BASIC]
            if b:
                i = sorted(b, key=lambda t: (-PRIOR[t[1]], -nsub(m, t[0]), t[0]))[0][0]
                f = featurise(m, i)
                if f is not None:
                    rec = dict(smiles=s, status='ok',
                               qsar_pka=float(full.predict(f.reshape(1, -1))[0]))
        rows.append(rec)
    pd.DataFrame(rows).to_csv(RES + 'h5_qsar_frag.csv', index=False)
    print('fragments done', len(rows), flush=True)

    rows = []
    for k, (c, si) in enumerate(zip(sites.canonical, sites.site_idx)):
        rec = dict(smiles=c, status='no_site')
        if si is not None and int(si) >= 0:
            m = Chem.MolFromSmiles(c)
            if m is not None:
                mm = neutralise(m) or m
                f = featurise(mm, int(si))
                if f is not None:
                    rec = dict(smiles=c, status='ok',
                               qsar_pka=float(full.predict(f.reshape(1, -1))[0]))
        rows.append(rec)
        if k and k % 2000 == 0:
            print(k, flush=True)
    pd.DataFrame(rows).to_csv(RES + 'h5_qsar_full.csv', index=False)
    print('full done', len(rows))


if __name__ == '__main__':
    main()
