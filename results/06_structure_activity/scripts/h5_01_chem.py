# H5 stage 1. Pure-RDKit chemistry substrate for the basicity descriptor.
# For every distinct canonical ionizable lipid: enumerate nitrogens, classify each
# one, pick the candidate basic sites, and cut a truncated headgroup fragment
# (radius 3 bonds from the site, functional groups and rings kept whole, cuts
# capped with implicit H which on a carbon is a methyl).
# main() reads <PKA_WORK>/s0_lipids.csv (one canonical SMILES per row) and writes <PKA_WORK>/h5_sites.csv. The
# pKa model script imports classify, nsub, BASIC and PRIOR from here.
import json, os, sys
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

RES = os.environ.get('PKA_WORK', 'pka_work') + '/'   # only main() uses it; the classifiers below are pure functions

# --- nitrogen class patterns. Order matters: first match wins.
SMA = [
    ('quaternary_N+',   '[NX4+;!$([NX4+][O-])]'),
    ('nitro',           '[N+](=O)[O-]'),
    ('amide_N',         '[NX3][CX3]=[OX1]'),
    ('sulfonamide_N',   '[NX3][SX4](=O)=O'),
    ('thioamide_N',     '[NX3][CX3]=[SX1]'),
    ('guanidine_N',     '[NX3][CX3](=[NX2])[NX3]'),
    ('amidine_N',       '[NX3][CX3]=[NX2]'),
    ('azide_N',         '[N]=[N+]=[N-]'),
    ('nitrile_N',       '[NX1]#[CX2]'),
    ('imine_N',         '[NX2]=[CX3]'),
    ('hydrazine_N',     '[NX3][NX3]'),
    ('aromatic_N_H',    '[nX3H1]'),
    ('aromatic_N_sub',  '[nX3H0;!$(n(:*):*(=O))]'),   # N-substituted pyrrole/imidazole
    ('aromatic_N_basic','[nX2]'),                      # pyridine / imidazole N3 type
    ('aniline_N',       '[NX3;H0,H1,H2;!$([NX3][CX3]=[OX1])]c'),
    ('amine_N',         '[NX3;H0,H1,H2;!$([NX3][CX3]=[OX1]);!$([NX3][SX4]);!$([NX3]a)]'),
]
PAT = [(n, Chem.MolFromSmarts(s)) for n, s in SMA]
# prior class basicity used only to RANK candidate sites, never reported as pKa
PRIOR = {'amine_N': 10.0, 'guanidine_N': 13.0, 'amidine_N': 11.0, 'hydrazine_N': 8.0,
         'aromatic_N_basic': 6.0, 'aniline_N': 4.6, 'imine_N': 5.0,
         'aromatic_N_H': 0.0, 'aromatic_N_sub': 0.0, 'amide_N': 0.0,
         'sulfonamide_N': 0.0, 'thioamide_N': 0.0, 'nitro': 0.0, 'azide_N': 0.0,
         'nitrile_N': 0.0, 'quaternary_N+': 0.0}
BASIC = {'amine_N', 'guanidine_N', 'amidine_N', 'hydrazine_N', 'aromatic_N_basic',
         'aniline_N', 'imine_N'}


def classify(mol):
    """Return {atom_idx: class} for every nitrogen."""
    out = {}
    hits = {}
    for name, p in PAT:
        if p is None:
            raise SystemExit('bad SMARTS ' + name)
        for m in mol.GetSubstructMatches(p):
            for a in m:
                if mol.GetAtomWithIdx(a).GetSymbol() != 'N':
                    continue
                hits.setdefault(a, []).append(name)
    order = [n for n, _ in PAT]
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'N':
            continue
        h = hits.get(a.GetIdx(), [])
        cls = 'other_N'
        for name in order:
            if name in h:
                cls = name
                break
        out[a.GetIdx()] = cls
    return out


def nsub(mol, idx):
    a = mol.GetAtomWithIdx(idx)
    return sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() != 'H')


def fragment(mol, idx, radius=3):
    """Atoms within `radius` bonds of idx, then rings and C=O / C=N / S=O groups
    completed, then written as SMILES. Open valences fill with implicit H, so a
    cut alkyl chain ends in a methyl."""
    keep = {idx}
    frontier = {idx}
    for _ in range(radius):
        nxt = set()
        for a in frontier:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetIdx() not in keep:
                    nxt.add(nb.GetIdx())
        keep |= nxt
        frontier = nxt
    ri = mol.GetRingInfo()
    changed = True
    while changed:
        changed = False
        for ring in ri.AtomRings():
            if keep & set(ring) and not set(ring) <= keep:
                keep |= set(ring)
                changed = True
        # complete multiple bonds and S=O so a carbonyl is never half-cut
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if b.GetBondTypeAsDouble() >= 2 and ((i in keep) ^ (j in keep)):
                keep |= {i, j}
                changed = True
        for a in list(keep):
            at = mol.GetAtomWithIdx(a)
            if at.GetSymbol() == 'S':
                for nb in at.GetNeighbors():
                    if nb.GetIdx() not in keep and nb.GetSymbol() == 'O':
                        keep.add(nb.GetIdx())
                        changed = True
    sm = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(keep), canonical=True)
    f = Chem.MolFromSmiles(sm)
    if f is None:
        sm2 = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(keep), canonical=True,
                                       isomericSmiles=False)
        f = Chem.MolFromSmiles(sm2)
        sm = sm2 if f is not None else sm
    # index of the site inside the fragment, by matching the atom map
    return (Chem.MolToSmiles(f) if f is not None else None), sm, len(keep)


def main():
    lip = pd.read_csv(RES + 's0_lipids.csv')
    rows = []
    for k, c in enumerate(lip.canonical):
        mol = Chem.MolFromSmiles(c)
        if mol is None:
            rows.append(dict(canonical=c, parse=0))
            continue
        cl = classify(mol)
        basic = [(i, v) for i, v in cl.items() if v in BASIC]
        counts = {}
        for v in cl.values():
            counts[v] = counts.get(v, 0) + 1
        # choose the primary site: highest prior, then most substituted, then lowest idx
        site = None
        if basic:
            site = sorted(basic, key=lambda t: (-PRIOR[t[1]], -nsub(mol, t[0]), t[0]))[0]
        frag_full = frag_r3 = None
        nf = 0
        if site is not None:
            frag_r3, _, nf = fragment(mol, site[0], 3)
        rows.append(dict(
            canonical=c, parse=1,
            n_N=sum(1 for a in mol.GetAtoms() if a.GetSymbol() == 'N'),
            n_basic_N=len(basic),
            n_amine_N=counts.get('amine_N', 0),
            n_arom_basic_N=counts.get('aromatic_N_basic', 0),
            n_aniline_N=counts.get('aniline_N', 0),
            n_amide_N=counts.get('amide_N', 0),
            n_quat_N=counts.get('quaternary_N+', 0),
            n_guanidine_N=counts.get('guanidine_N', 0),
            site_idx=(site[0] if site else -1),
            site_class=(site[1] if site else 'none'),
            site_nsub=(nsub(mol, site[0]) if site else 0),
            frag_r3=frag_r3, frag_atoms=nf,
            formal_charge=Chem.GetFormalCharge(mol),
        ))
        if k % 2000 == 0:
            print(k, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RES + 'h5_sites.csv', index=False)
    meta = dict(
        n_lipids=int(len(d)), n_unparsed=int((d.parse == 0).sum()),
        site_class_counts={k: int(v) for k, v in d.site_class.value_counts().items()},
        n_basic_N_counts={str(k): int(v) for k, v in d.n_basic_N.value_counts().sort_index().items()},
        zero_basic_with_quat=int(((d.n_basic_N == 0) & (d.n_quat_N > 0)).sum()),
        zero_basic_no_quat=int(((d.n_basic_N == 0) & (d.n_quat_N == 0)).sum()),
        distinct_frag_r3=int(d.frag_r3.nunique()),
    )
    json.dump(meta, open(RES + 'h5_01_sites.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
