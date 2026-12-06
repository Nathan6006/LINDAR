"""Permutation null for the provenance classifier (LIVE corpus). python3 -I results/01_provenance/scripts/perm.py <arm> -> outputs/perm_<arm>.json
Statistic: balanced accuracy of a RidgeClassifier-style linear model (closed form, one-vs-rest least squares) on the 256-component SVD of the full feature set
(S+F+GC; SVD is unsupervised, labels are not used) with FIXED 5 random folds. Observed vs 1,000 label permutations (class sizes preserved).
This linear statistic is not the random-forest headline; the null and the observed value use the same model, as in the classifier."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold
from feats import build, OUT
arm = sys.argv[1]; NP = 1000; D = build(arm); res = {}
X = np.hstack([D['S'], D['F'], D['G']]).astype(np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
Z = TruncatedSVD(256, random_state=0).fit_transform(X).astype(np.float64); Z = np.hstack([Z, np.ones((len(Z), 1))])
rng = np.random.default_rng(20261201)
def ba(Yoh, y_idx, folds, Zm, minv, S):
    pred = np.empty(len(y_idx), dtype=int)
    for f, (tr, te) in enumerate(folds):
        W = minv[f] @ (Zm[tr].T @ Yoh[tr]); pred[te] = (Zm[te] @ W).argmax(1)
    rec = [(pred[y_idx == c] == c).mean() for c in range(S)]; return float(np.mean(rec))
for level, lab in (('experiment', D['exp']), ('publication', D['pub']), ('lab', D['lab'])):
    cls = sorted(c for c in set(lab) if len({D['il'][i] for i in np.where(lab == c)[0]}) >= 20); m = np.isin(lab, cls)
    y = np.array([cls.index(c) for c in lab[m]]); S = len(cls); Zm = Z[m]; n = len(y)
    folds = list(KFold(5, shuffle=True, random_state=0).split(Zm)); minv = []
    for tr, te in folds: A = Zm[tr].T @ Zm[tr] + 1.0 * np.eye(Zm.shape[1]); minv.append(np.linalg.inv(A))
    Yoh = np.eye(S)[y]; obs = ba(Yoh, y, folds, Zm, minv, S); null = []; t = time.time()
    for _ in range(NP):
        yp = rng.permutation(y); null.append(ba(np.eye(S)[yp], yp, folds, Zm, minv, S))
    null = np.array(null)
    res[level] = {'S': S, 'n_records': int(n), 'observed_linear_ba': obs, 'chance_1_over_S': 1 / S, 'null_mean': float(null.mean()), 'null_sd': float(null.std()), 'null_max': float(null.max()), 'n_perm': NP, 'P_empirical': float((1 + (null >= obs).sum()) / (NP + 1)), 'seconds': round(time.time() - t)}
    print(level, res[level], flush=True)
json.dump(res, open(os.path.join(OUT, f'perm_{arm}.json'), 'w'), indent=1)
