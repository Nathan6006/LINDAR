"""Provenance classifier on the LIVE corpus: python3 -I classify.py <arm> -> results/classify_<arm>.json (checkpointed per config).
Classes: experiment / publication / lab, classes with >= 20 distinct ionizable lipids in the arm. Chance = 1/S (S = classes reaching the classifier).
Random forest (100 trees, class_weight balanced_subsample), pooled out-of-fold balanced accuracy, 5 folds.
Splits: random (stratified) | exact (all records of one canonical IL in one fold) | butina60 | butina70 (count-ECFP4 Tanimoto clusters in one fold)."""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
warnings.filterwarnings('ignore')
from feats import build, OUT, C
arm = sys.argv[1]; fn = os.path.join(OUT, f'classify_{arm}.json')
res = json.load(open(fn)) if os.path.exists(fn) else {}
D = build(arm); n = D['n']
print(arm, 'records', n, 'features S/F/G', D['S'].shape[1], D['F'].shape[1], D['G'].shape[1], flush=True)
bu = {60: np.load(os.path.join(C, 'butina_60.npy')), 70: np.load(os.path.join(C, 'butina_70.npy'))}
FS = {'S': [D['S']], 'S+F': [D['S'], D['F']], 'S+GC': [D['S'], D['G']], 'S+F+GC': [D['S'], D['F'], D['G']]}
def folds(kind, y, il):
    if kind == 'random': return list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    g = {'exact': il, 'butina60': bu[60][il], 'butina70': bu[70][il]}[kind]
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g))
def run(level, fset, kind):
    key = f'{level}|{fset}|{kind}'
    if key in res: return
    y_all = {'experiment': D['exp'], 'publication': D['pub'], 'lab': D['lab']}[level]
    cls = {c for c in set(y_all) if len({D['il'][i] for i in np.where(y_all == c)[0]}) >= 20}
    m = np.array([c in cls for c in y_all]); y = y_all[m]; il = D['il'][m]
    X = np.hstack([a[m] for a in FS[fset]]); S = len(cls)
    t = time.time(); pred = np.empty(len(y), dtype=object)
    for tr, te in folds(kind, y, il):
        clf = RandomForestClassifier(n_estimators=100, max_features='sqrt', class_weight='balanced_subsample', n_jobs=8, random_state=0).fit(X[tr], y[tr]); pred[te] = clf.predict(X[te])
    vals, cnt = np.unique(y, return_counts=True)
    res[key] = {'S': S, 'n_records': int(len(y)), 'n_features': int(X.shape[1]), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)), 'accuracy': float(accuracy_score(y, pred)), 'chance_1_over_S': 1 / S, 'majority_class_rate': float(cnt.max() / len(y)), 'seconds': round(time.time() - t)}
    json.dump(res, open(fn, 'w'), indent=1); print(key, res[key], flush=True)
fsets = ['S', 'S+F', 'S+GC', 'S+F+GC']
for level in ('experiment', 'publication', 'lab'):
    for fs in fsets: run(level, fs, 'random')
    for kind in ('exact', 'butina60', 'butina70'):
        for fs in ('S', 'S+F+GC'): run(level, fs, kind)
