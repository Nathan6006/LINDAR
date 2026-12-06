"""Section 2 descriptive numbers on the LIVE corpus (after prep.py). python3 -I descriptive.py -> results/descriptive.json"""
import csv, json, os, collections, statistics as st
import numpy as np
from sklearn.decomposition import PCA
csv.field_size_limit(1 << 28)
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
OUT = os.path.join(ROOT, 'results', '01_provenance', 'outputs'); C = os.path.join(OUT, 'cache'); R = OUT; os.makedirs(C, exist_ok=True)
rows = []
for a in ('vitro', 'vivo'):
    for r in csv.DictReader(open(os.path.join(ROOT, 'data', f'data_{a}.csv'))): r['_arm'] = a; rows.append(r)
idx = json.load(open(os.path.join(C, 'il_index.json'))); ils = idx['ils']; conn = idx['conn']; pos = {s: i for i, s in enumerate(ils)}
fp = np.load(os.path.join(C, 'il_fp.npy')); res = {}
for r in rows: r['_i'] = pos[r['IL_SMILES']]
res['n_rows'] = len(rows); res['n_unique_lipids'] = len(ils)
res['n_unique_lipids_by_arm'] = {a: len({r['_i'] for r in rows if r['_arm'] == a}) for a in ('vitro', 'vivo')}
res['n_lipids_in_both_arms'] = len({r['_i'] for r in rows if r['_arm'] == 'vitro'} & {r['_i'] for r in rows if r['_arm'] == 'vivo'})
# ---- records = unique (experiment, lipid)
rec = sorted({(r['Experiment_ID'], r['_i']) for r in rows}); rec_exp = np.array([e for e, _ in rec]); rec_i = np.array([i for _, i in rec]); N = len(rec)
res['n_records_exp_lipid'] = N; res['n_experiments'] = len(set(rec_exp))
# ---- PCA on unique lipids (log1p counts)
X = np.log1p(fp.astype(np.float32)); pca = PCA(n_components=10, random_state=0).fit(X); Z = pca.transform(X)
res['pca_var_ratio_pc1_pc2'] = [float(v) for v in pca.explained_variance_ratio_[:2]]
def eta2(v, g):
    gm = v.mean(); ss_t = ((v - gm) ** 2).sum(); ss_b = 0.0
    for k in set(g):
        m = g == k; ss_b += m.sum() * (v[m].mean() - gm) ** 2
    return float(ss_b / ss_t)
res['pca_eta2_experiment_pc1_pc2'] = [eta2(Z[rec_i, 0], rec_exp), eta2(Z[rec_i, 1], rec_exp)]
np.savez(os.path.join(R, 'pca_plot.npz'), Z=Z[:, :2], rec_i=rec_i, rec_exp=rec_exp)
# ---- distances: count-Tanimoto (sum min / sum max) over records
rng = np.random.default_rng(20261201); NP = 4_000_000
a = rng.integers(0, N, NP); b = rng.integers(0, N, NP); keep = a != b; a, b = a[keep], b[keep]
fi = fp.astype(np.int16); d = np.empty(len(a), dtype=np.float32)
for s in range(0, len(a), 20000):
    x = fi[rec_i[a[s:s + 20000]]]; y = fi[rec_i[b[s:s + 20000]]]
    mn = np.minimum(x, y).sum(1); mx = np.maximum(x, y).sum(1); d[s:s + 20000] = 1 - mn / np.maximum(mx, 1)
lab_e = np.unique(rec_exp, return_inverse=True)[1]
def stat(lab):
    w = lab[a] == lab[b]; return float(np.median(d[~w]) - np.median(d[w])), float(np.median(d[w])), float(np.median(d[~w])), int(w.sum())
obs = stat(lab_e); res['dist'] = {'n_pairs': int(len(a)), 'within_median': obs[1], 'between_median': obs[2], 'diff': obs[0], 'n_within_pairs': obs[3]}
null = []
for _ in range(1000): null.append(stat(rng.permutation(lab_e))[0])
res['dist']['perm_null_mean_diff'] = float(np.mean(null)); res['dist']['perm_null_max_diff'] = float(np.max(null)); res['dist']['P_perm'] = float((1 + sum(n >= obs[0] for n in null)) / 1001); res['dist']['n_perm'] = 1000
# same-IL between-screen pairs (distance 0) removed as sensitivity
w = lab_e[a] == lab_e[b]; nz = rec_i[a] != rec_i[b]
res['dist']['between_median_excluding_identical_lipid_pairs'] = float(np.median(d[(~w) & nz])); res['dist']['within_median_excluding_identical'] = float(np.median(d[w & nz]))
# macro: per experiment (>=20 records) median distance to its own records vs to others (own-vs-other pairs)
mac = []
cnt = collections.Counter(lab_e)
for e in [k for k, v in cnt.items() if v >= 20]:
    inp = ((lab_e[a] == e) | (lab_e[b] == e)); wi = inp & (lab_e[a] == lab_e[b]); bt = inp & (lab_e[a] != lab_e[b])
    if wi.sum() >= 30 and bt.sum() >= 30: mac.append(float(np.median(d[bt]) - np.median(d[wi])))
res['dist']['macro_per_experiment'] = {'n_experiments': len(mac), 'median_between_minus_within': float(np.median(mac)), 'frac_positive': float(np.mean(np.array(mac) > 0))}
# ---- building blocks (fragment columns are filled on a minority of rows: report denominators)
def blocks(cols, label):
    ex = collections.defaultdict(set); rws = 0; exps = set()
    for r in rows:
        bs = {r[c].strip() for c in cols if r[c].strip()}
        if bs: rws += 1; exps.add(r['Experiment_ID'])
        for b in bs: ex[b].add(r['Experiment_ID'])
    n = len(ex); one = sum(len(v) == 1 for v in ex.values())
    return {'rows_with_data': rws, 'experiments_with_data': len(exps), 'distinct': n, 'in_one_experiment': one, 'pct_in_one_experiment': (100 * one / n if n else None)}
res['blocks_heads'] = blocks(['IL_head_SMILES'], 'head'); res['blocks_tails'] = blocks(['IL_tail1_SMILES', 'IL_tail2_SMILES', 'IL_tail3_SMILES', 'IL_tail4_SMILES'], 'tail')
res['blocks_heads_by_arm'] = {}
# ---- overlap
lab = {r['Experiment_ID']: r['lab'] for r in rows}; pub = {r['Experiment_ID']: r['Publication_PMID'] for r in rows}
def overlap(rows_, key):
    ex = collections.defaultdict(set); labs = collections.defaultdict(set); pubs = collections.defaultdict(set); nr = collections.Counter()
    for r in rows_:
        k = key(r); ex[k].add(r['Experiment_ID']); labs[k].add(lab.get(r['Experiment_ID'], r.get('lab', ''))); pubs[k].add(r['Publication_PMID']); nr[k] += 1
    o = {'n_groups': len(ex), 'rows': len(rows_)}
    for nm, g in (('experiments', ex), ('publications', pubs), ('labs', labs)):
        sh = [k for k, v in g.items() if len(v) > 1]; o[f'shared_across_{nm}'] = {'n_groups': len(sh), 'pct_groups': 100 * len(sh) / len(g), 'rows': sum(nr[k] for k in sh), 'pct_rows': 100 * sum(nr[k] for k in sh) / len(rows_)}
    o['labs_hist'] = dict(sorted(collections.Counter(len(v) for v in labs.values()).items()))
    return o
res['overlap_exact'] = overlap(rows, lambda r: r['_i']); res['overlap_conn'] = overlap(rows, lambda r: conn[r['_i']])
res['overlap_exact_by_arm'] = {a_: overlap([r for r in rows if r['_arm'] == a_], lambda r: r['_i']) for a_ in ('vitro', 'vivo')}
# most widely shared lipids
labs_by_il = collections.defaultdict(set); nm = {}
for r in rows: labs_by_il[r['_i']].add(r['lab']); nm.setdefault(r['_i'], r['IL_name'])
top = sorted(labs_by_il.items(), key=lambda kv: -len(kv[1]))[:12]; res['top_shared_lipids'] = [{'IL_name': nm[i], 'n_labs': len(v), 'rows': sum(1 for r in rows if r['_i'] == i)} for i, v in top]
# ---- same comparison on the LNPDB transfection baseline (no BroadPharm blank-method rows)
O = [r for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'Original_LNPDB.csv'))) if r['Experiment_method'] not in {'uptake', 'diameter', 'zeta_potential', 'hemolysis_percent', ''}]
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
for r in O:
    m = Chem.MolFromSmiles(r['IL_SMILES']); r['_k'] = Chem.MolToSmiles(m) if m else None; r['_ik'] = (Chem.MolToInchiKey(m)[:14] if m else None)
exs = collections.defaultdict(set); pubs = collections.defaultdict(set); nr = collections.Counter(); exs2 = collections.defaultdict(set); nr2 = collections.Counter()
for r in O:
    if r['_k']: exs[r['_k']].add(r['Experiment_ID']); pubs[r['_k']].add(r['Publication_PMID']); nr[r['_k']] += 1
    if r['_ik']: exs2[r['_ik']].add(r['Experiment_ID']); nr2[r['_ik']] += 1
res['lnpdb_transfection'] = {'rows': len(O), 'unique_lipids': len(exs), 'exact_shared_across_experiments': {'n': sum(len(v) > 1 for v in exs.values()), 'rows': sum(nr[k] for k, v in exs.items() if len(v) > 1)}, 'exact_shared_across_publications': {'n': sum(len(v) > 1 for v in pubs.values()), 'rows': sum(nr[k] for k, v in pubs.items() if len(v) > 1)}, 'conn_shared_across_experiments': {'n': sum(len(v) > 1 for v in exs2.values()), 'rows': sum(nr2[k] for k, v in exs2.items() if len(v) > 1)}}
json.dump(res, open(os.path.join(R, 'descriptive.json'), 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str)[:6000])
