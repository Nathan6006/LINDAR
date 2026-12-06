"""Experiment-level confusion structure (LIVE corpus): are the classifier's errors inside the same laboratory / publication? python3 -I confusion.py
Same RF and 5-fold random split as classify.py (S+F+GC headline and S only); pooled out-of-fold predictions; saves results/confusion_<arm>.npz and confusion.json."""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
from feats import build, OUT
out = {}
for arm in ('vitro', 'vivo'):
    D = build(arm); lab_e = D['exp']
    cls = {c for c in set(lab_e) if len({D['il'][i] for i in np.where(lab_e == c)[0]}) >= 20}; m = np.array([c in cls for c in lab_e])
    y = lab_e[m]; labs = D['lab'][m]; pubs = D['pub'][m]
    meta = {}
    for e, l, p in zip(y, labs, pubs): meta[e] = (l, p)
    order = sorted(meta, key=lambda e: (meta[e][0], meta[e][1], e)); idx = {e: i for i, e in enumerate(order)}
    for fs, parts in (('S+F+GC', [D['S'], D['F'], D['G']]), ('S', [D['S']])):
        X = np.hstack([p[m] for p in parts]); pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            pred[te] = RandomForestClassifier(100, max_features='sqrt', class_weight='balanced_subsample', n_jobs=8, random_state=0).fit(X[tr], y[tr]).predict(X[te])
        S = len(order); cm = np.zeros((S, S), dtype=np.int64)
        for t, p in zip(y, pred): cm[idx[t], idx[p]] += 1
        err = pred != y; n_err = int(err.sum())
        same_lab = sum(meta[t][0] == meta[p][0] for t, p in zip(y[err], pred[err])); same_pub = sum(meta[t][1] == meta[p][1] for t, p in zip(y[err], pred[err]))
        # expectation if a wrong prediction were drawn uniformly among the other classes
        exp_lab = np.mean([np.mean([meta[o][0] == meta[t][0] for o in order if o != t]) for t in y[err]]) if n_err else 0
        exp_pub = np.mean([np.mean([meta[o][1] == meta[t][1] for o in order if o != t]) for t in y[err]]) if n_err else 0
        key = f'{arm}|{fs}'
        out[key] = {'S': S, 'n_records': int(len(y)), 'n_errors': n_err, 'accuracy': float(1 - n_err / len(y)), 'errors_same_lab': int(same_lab), 'frac_errors_same_lab': same_lab / max(n_err, 1), 'expected_if_uniform_same_lab': float(exp_lab), 'errors_same_publication': int(same_pub), 'frac_errors_same_publication': same_pub / max(n_err, 1), 'expected_if_uniform_same_pub': float(exp_pub), 'n_labs': len({v[0] for v in meta.values()})}
        np.savez(os.path.join(OUT, f'confusion_{arm}_{fs.replace("+", "")}.npz'), cm=cm, order=np.array(order), labs=np.array([meta[e][0] for e in order]), pubs=np.array([meta[e][1] for e in order]))
        print(key, out[key], flush=True)
json.dump(out, open(os.path.join(OUT, 'confusion.json'), 'w'), indent=1)
