"""Record and feature construction for the provenance classifier (LIVE corpus). Unit = unique LNP per experiment within an arm:
key = (experiment, canonical IL, IL/HL/CHL/PEG/fifth-component molar ratios and names). Features:
  S   structure: count ECFP4 (radius 2, 2048 bits) of the ionizable lipid
  F   formulation (composition only): 5 molar ratios + IL:nucleic-acid mass ratio (blank -> 0 plus a missing flag) and one-hot names of helper, cholesterol, PEG, fifth component (names with >= 10 records in the arm, else 'other')
  GC  group context (context_groups.py): Model_type and Cargo_type grouped a priori into 10 columns (6 lineage groups + primary flag + 3 cargo groups); mean over the rows of a record.
      context_groups.py lacks BMDM and human_CD8_T_lymphocyte_primary (both 11-12 in vitro rows): added to ctx_immune (the second also to primary) by the same lineage rule.
      IN VIVO has no GC definition in context_groups.py (Model_type is the mouse strain, Cargo_type the reporter/payload): an a-priori grouping is defined here (see IV_*), flagged in the report.
Withheld: IL_name, Experiment_ID, publication fields, lab, readout/method, dose, route, buffers, mixing method, values."""
import csv, json, os, sys, collections
import numpy as np
csv.field_size_limit(1 << 28)
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
OUT = os.path.join(ROOT, 'results', '01_provenance', 'outputs'); C = os.path.join(OUT, 'cache')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context_groups as cg
MODEL_GROUPS = {k: list(v) for k, v in cg.MODEL_GROUPS.items()}
MODEL_GROUPS['ctx_immune'] += ['BMDM', 'human_CD8_T_lymphocyte_primary']
PRIMARY = list(cg.PRIMARY) + ['human_CD8_T_lymphocyte_primary']; CARGO_GROUPS = cg.CARGO_GROUPS
IV_MODEL = {'iv_B6_family': ['Mouse_B6', 'Mouse_Ai9', 'Mouse_Ai14', 'Mouse_APOEko'], 'iv_BALBc': ['Mouse_BALBc'], 'iv_outbred': ['Mouse_ICR', 'Mouse_CD1'], 'iv_unspecified': ['Mouse_unspecified']}
IV_PRIMARY = ['Mouse_Ai9', 'Mouse_Ai14', 'Mouse_APOEko']      # engineered lines flag
IV_CARGO = {'iv_reporter_lum': ['FLuc', 'NLuc', 'RLuc'], 'iv_barcode': ['nucleotide_barcode', 'peptide_barcode'], 'iv_secreted': ['hEPO', 'FVII', 'Thy1.1', 'aVHH'], 'iv_editing': ['Cre', 'Cas9_mRNA_TTR_sgRNA', 'Cas9_RNP', 'base_editor']}
NUM = ['IL_molratio', 'HL_molratio', 'CHL_molratio', 'PEG_molratio', 'fifthcomponent_molratio', 'IL_to_nucleicacid_massratio']
NAMES = ['HL_name', 'CHL_name', 'PEG_name', 'fifthcomponent_name']
KEY = ['Experiment_ID', 'IL_SMILES', 'IL_molratio', 'HL_name', 'HL_molratio', 'CHL_name', 'CHL_molratio', 'PEG_name', 'PEG_molratio', 'fifthcomponent_name', 'fifthcomponent_molratio']
def fnum(x):
    try: return float(x)
    except Exception: return np.nan
def load_rows(arm):
    return [r for r in csv.DictReader(open(os.path.join(ROOT, 'data', f'data_{arm}.csv')))]
def build(arm):
    idx = json.load(open(os.path.join(C, 'il_index.json'))); pos = {s: i for i, s in enumerate(idx['ils'])}; fp = np.load(os.path.join(C, 'il_fp.npy'))
    rows = load_rows(arm); groups = collections.OrderedDict()
    for r in rows: groups.setdefault(tuple(r[k] for k in KEY), []).append(r)
    recs = [(k, v) for k, v in groups.items()]
    n = len(recs); il = np.array([pos[k[1]] for k, _ in recs]); exp = np.array([k[0] for k, _ in recs])
    pub = np.array([v[0]['Publication_PMID'] for _, v in recs]); lab = np.array([v[0]['lab'] for _, v in recs])
    S = fp[il].astype(np.float32); names = [f'ecfp_{i}' for i in range(2048)]
    # F
    cols = []; fn = []
    for c in NUM:
        v = np.array([np.nanmedian([fnum(r[c]) for r in vs]) if any(r[c].strip() not in ('', 'NA') for r in vs) else np.nan for _, vs in recs], dtype=np.float64)
        miss = np.isnan(v); v = np.where(miss, 0.0, v); cols += [v, miss.astype(float)]; fn += [c, c + '_missing']
    for c in NAMES:
        vals = [vs[0][c].strip() for _, vs in recs]; cnt = collections.Counter(vals); keep = {k for k, x in cnt.items() if x >= 10}
        vals = [x if x in keep else 'other' for x in vals]
        for cat in sorted(set(vals)): cols.append(np.array([x == cat for x in vals], dtype=float)); fn.append(f'{c}={cat}')
    F = np.stack(cols, 1).astype(np.float32)
    # GC
    if arm == 'vitro': mg, pr, cgp = MODEL_GROUPS, PRIMARY, CARGO_GROUPS
    else: mg, pr, cgp = IV_MODEL, IV_PRIMARY, IV_CARGO
    gcn = list(mg) + ['ctx_primary'] + list(cgp); G = np.zeros((n, len(gcn)), dtype=np.float32); unc = collections.Counter()
    for i, (_, vs) in enumerate(recs):
        for r in vs:
            m, c = r['Model_type'], r['Cargo_type']; hit = False
            for j, (g, mem) in enumerate(mg.items()):
                if m in mem: G[i, j] += 1; hit = True
            if m in pr: G[i, len(mg)] += 1
            if not hit: unc[('Model_type', m)] += 1
            hit = False
            for j, (g, mem) in enumerate(cgp.items()):
                if c in mem: G[i, len(mg) + 1 + j] += 1; hit = True
            if not hit: unc[('Cargo_type', c)] += 1
        G[i] /= len(vs)
    assert not unc, ('uncovered context values', dict(unc))
    return dict(n=n, il=il, exp=exp, pub=pub, lab=lab, S=S, F=F, G=G, Sn=names, Fn=fn, Gn=gcn, rows=rows)
