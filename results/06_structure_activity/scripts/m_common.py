"""Stream M shared helpers (own module; p3lib/p3meta untouched).
Own vivo block = Experiment_ID | Model_type | Model_target | Route  (p3lib's omits Model_type; AH_2026 mixes B6 + ApoE-KO).
Item = (block, lipid): mean Experiment_value over rows (formulation/replicate rows)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, p3meta
RES = p3lib.OUT
CLEAN = set(p3lib.audited_clean_experiments())

def vivo():
    d = p3lib.load('vivo').copy()
    d = d[(d.IL_SMILES != '') & d.Experiment_value.notna()].copy()
    for c in ['Model_type', 'Model_target', 'Route_of_administration']:
        d[c] = d[c].where(d[c] != '', 'NA')
    d['mblock'] = d.Experiment_ID + '|' + d.Model_type + '|' + d.Model_target + '|' + d.Route_of_administration
    d['clean'] = d.Experiment_ID.isin(CLEAN)
    return d

def feats():
    return p3meta.feat_table()

FEATS = [c for c in pd.read_csv(RES + '/mol_features.csv.gz', nrows=2).columns if c != 'IL_SMILES']

def item_table(d, with_feats=True):
    g = d.groupby(['mblock', 'IL_SMILES'], sort=False).agg(
        value=('Experiment_value', 'mean'), nrow=('Experiment_value', 'size'), lab=('lab', 'first'),
        exp=('Experiment_ID', 'first'), strain=('Model_type', 'first'), target=('Model_target', 'first'),
        route=('Route_of_administration', 'first'), IL_name=('IL_name', 'first'), caveat=('caveat', 'max'),
        HL=('HL_name', 'first'), PEG=('PEG_name', 'first'), unit=('value_normalization_unit', 'first')).reset_index()
    if with_feats:
        t = t = g.merge(feats(), on='IL_SMILES', how='left')
        return t
    return g

def pct(s):
    """within-group midrank percentile (rank-0.5)/n"""
    return (s.rank(method='average') - 0.5) / s.notna().sum()

def re_lab(est):
    """est: DataFrame[lab, eff, se]. Equal-weight-by-lab t-test + DL RE. returns dict"""
    est = est.dropna(subset=['eff'])
    k = len(est)
    if k == 0: return dict(n_labs=0)
    eff = est.eff.values
    out = dict(n_labs=k, lab_mean=float(eff.mean()), pos=int((eff > 0).sum()), neg=int((eff < 0).sum()))
    if k >= 3:
        t = stats.ttest_1samp(eff, 0)
        out['p_t'] = float(t.pvalue)
    else: out['p_t'] = np.nan
    return out
