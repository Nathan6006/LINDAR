"""Accuracy split by whether the record's lipid occurs in more than one class (shared/control lipids) for the headline configs. python3 -I extra.py"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
warnings.filterwarnings('ignore')
from feats import build, OUT
res = {}
for arm in ('vitro', 'vivo'):
    D = build(arm)
    for level, lab in (('experiment', D['exp']), ('publication', D['pub']), ('lab', D['lab'])):
        cls = {c for c in set(lab) if len({D['il'][i] for i in np.where(lab == c)[0]}) >= 20}; m = np.array([c in cls for c in lab]); y = lab[m]; il = D['il'][m]
        cl = defaultdict(set)
        for i, c in zip(il, y): cl[i].add(c)
        multi = np.array([len(cl[i]) > 1 for i in il])
        for fs, parts in (('S', [D['S']]), ('S+F+GC', [D['S'], D['F'], D['G']])):
            X = np.hstack([p[m] for p in parts])
            for kind in ('random', 'exact'):
                sp = StratifiedKFold(5, shuffle=True, random_state=0).split(X, y) if kind == 'random' else StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, il)
                pred = np.empty(len(y), dtype=object)
                for tr, te in sp: pred[te] = RandomForestClassifier(100, max_features='sqrt', class_weight='balanced_subsample', n_jobs=8, random_state=0).fit(X[tr], y[tr]).predict(X[te])
                k = f'{arm}|{level}|{fs}|{kind}'
                res[k] = {'balanced_accuracy': float(balanced_accuracy_score(y, pred)), 'n_records': int(len(y)), 'n_shared_lipid_records': int(multi.sum()), 'acc_unshared': float((pred[~multi] == y[~multi]).mean()), 'acc_shared': float((pred[multi] == y[multi]).mean()) if multi.sum() else None}
                print(k, res[k], flush=True)
json.dump(res, open(os.path.join(OUT, 'extra_shared_split.json'), 'w'), indent=1)
