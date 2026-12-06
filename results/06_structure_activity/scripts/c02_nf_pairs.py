"""C02 'skeleton-keyed' matched pairs: chemist-named, ARCHITECTURE-PRESERVING edits, including all-sites edits that a
single-cut MMP cannot express (both tails changed together).  For each rule a normal form maps a molecule to
(key, tokens): the key is the canonical SMILES of the molecule with the varying feature masked/collapsed; tokens are the
masked features aligned to canonical atom-rank classes.  Two molecules with the same key and different tokens differ ONLY
in the masked feature (everything else, incl. every other tail length, headgroup, linker, is identical).
Rules:
  RUN    maximal runs of acyclic CH2 (D2, 2 H) collapsed to one token whose value = run length (>=1).
         token type T = run touches a terminal CH3 (tail end), I = internal run (spacer / between functional groups).
  UNSAT  acyclic non-conjugated C=C (both carbons only C/H neighbours) hydrogenated; token value = number of such C=C
         (positions not aligned, so '+1 C=C' pools positional isomers).
  XCO    atom X in C(=O)-X-C (X = O, NH, S; D2) masked -> ester / secondary amide / thioester, all else identical.
  YCO    atom Y in Y-C(=O)-O-C (Y = CH2, O, NH; D2) masked -> ester / carbonate / carbamate, all else identical.
  DEOXO  carbonyl O deleted (C(=O)->CH2); token = (flank types) of each deleted carbonyl -> ester->ether, amide->amine ...
  SS     S-S replaced by C-C (key); token = number of disulfides -> disulfide vs ethylene in the SAME skeleton.
Output outputs/cache/c02_pairs_nf.csv.gz.  Orientation: numeric Delta>0 => E is the longer / more unsaturated; string tokens:
E = lexicographically larger value.  Only pairs co-occurring in >=1 block are kept; Delta in {+-1,+-2,+-3} for RUN.
"""
import os, sys, time, itertools, collections
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import p3lib, c_common

P = Chem.MolFromSmarts
PAT_XCO = P("[CX3](=O)-[$([OX2;D2]),$([NX3;H1;D2]),$([SX2;D2])]-[#6]")
PAT_YCO = P("[$([CX4;D2;!R]),$([OX2;D2]),$([NX3;H1;D2])]-[CX3](=O)-[OX2;D2]-[#6]")
PAT_CO = P("[CX3;D3](=O)")
PAT_SS = P("[SX2]-[SX2]")


def _xe(rw, idx, iso=0):
    a = rw.GetAtomWithIdx(idx); a.SetAtomicNum(54); a.SetIsotope(iso); a.SetFormalCharge(0)
    a.SetNumExplicitHs(0); a.SetNoImplicit(True); a.SetIsAromatic(False)


def finish(rw, tok_atoms):
    """canonical key + tokens aligned by rank class. tok_atoms: list of (atom idx in rw, value)."""
    m = rw.GetMol(); m.UpdatePropertyCache(strict=False)
    key = Chem.MolToSmiles(m, isomericSmiles=True)
    rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    return key, tuple(sorted((rk[i], v) for i, v in tok_atoms))


def nf_run(mol):
    cand = set()
    for a in mol.GetAtoms():
        if (a.GetAtomicNum() == 6 and not a.IsInRing() and a.GetDegree() == 2 and a.GetTotalNumHs() == 2
                and all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds())):
            cand.add(a.GetIdx())
    if not cand: return None
    seen = set(); runs = []
    for s in sorted(cand):
        if s in seen: continue
        st = [s]; comp = []; seen.add(s)
        while st:
            u = st.pop(); comp.append(u)
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in cand and v not in seen: seen.add(v); st.append(v)
        runs.append(comp)
    rw = Chem.RWMol(mol); remove = []; toks = []
    for comp in runs:
        cs = set(comp)
        ext = []   # (run atom, external nbr)
        for u in comp:
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                if nb.GetIdx() not in cs: ext.append((u, nb.GetIdx()))
        if len(ext) != 2: return None
        (e1, n1), (e2, n2) = ext
        term = any(mol.GetAtomWithIdx(n).GetAtomicNum() == 6 and mol.GetAtomWithIdx(n).GetDegree() == 1 for n in (n1, n2))
        keep = e1
        if len(comp) > 1:
            if not rw.GetBondBetweenAtoms(keep, n2) and n2 != n1: pass
        _xe(rw, keep, 1 if term else 2)
        toks.append((keep, len(comp) + 100 * (1 if term else 2)))
        for u in comp:
            if u != keep: remove.append(u)
        if len(comp) > 1:
            rw.AddBond(keep, n2, Chem.BondType.SINGLE)
    # remove bonds then atoms (descending)
    for u in sorted(remove, reverse=True):
        rw.RemoveAtom(u)
    # token atom indices shift: recompute mapping
    shift = lambda i: i - sum(1 for r in remove if r < i)
    toks = [(shift(i), v) for i, v in toks]
    key, tk = finish(rw, toks)
    # encode type in rank class automatically through isotope; value int
    return key, tk


def nf_unsat(mol):
    rw = Chem.RWMol(mol); n = 0
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.IsInRing(): continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6: continue
        ok = True
        for a, o in ((a1, a2), (a2, a1)):
            for nb in a.GetNeighbors():
                if nb.GetIdx() == o.GetIdx(): continue
                if nb.GetAtomicNum() != 6 or nb.GetIsAromatic() or any(bb.GetBondType() != Chem.BondType.SINGLE for bb in nb.GetBonds()):
                    ok = False
        if ok:
            rw.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE); n += 1
    m = rw.GetMol(); Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m), ((0, n),)


def nf_mask(mol, pat, pos, namefn):
    ms = mol.GetSubstructMatches(pat)
    idxs = sorted({m[pos] for m in ms})
    if not idxs: return None
    rw = Chem.RWMol(mol); toks = []
    for i in idxs:
        a = mol.GetAtomWithIdx(i)
        toks.append((i, namefn(a))); _xe(rw, i, 0)
    return finish(rw, toks)


def nm(a):
    s = a.GetSymbol()
    if s == "N": return "NH"
    if s == "C": return "CH2"
    return s


def nf_xco(mol): return nf_mask(mol, PAT_XCO, 2, nm)
def nf_yco(mol): return nf_mask(mol, PAT_YCO, 0, nm)


def nf_deoxo(mol):
    ms = mol.GetSubstructMatches(PAT_CO)
    if not ms: return None
    rw = Chem.RWMol(mol); rem = []; toks = []
    for c, o in ms:
        ca = mol.GetAtomWithIdx(c)
        fl = sorted(nb.GetSymbol() if nb.GetIdx() != o else "" for nb in ca.GetNeighbors())
        fl = "".join(sorted(x for x in fl if x))
        # require flanks: carbonyl C has 2 non-O neighbours (C/N/O/S) -> label by symbols
        toks.append((c, fl)); rem.append(o)
    for o in sorted(rem, reverse=True): rw.RemoveAtom(o)
    sh = lambda i: i - sum(1 for r in rem if r < i)
    toks = [(sh(c), v) for c, v in toks]
    for c, _ in toks:
        a = rw.GetAtomWithIdx(c); a.SetNumExplicitHs(0); a.SetNoImplicit(False)
    m = rw.GetMol()
    try: Chem.SanitizeMol(m)
    except Exception: return None
    rk = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    return Chem.MolToSmiles(m), tuple(sorted((rk[i], v) for i, v in toks))


def nf_ss(mol):
    ms = mol.GetSubstructMatches(PAT_SS)
    if not ms: return Chem.MolToSmiles(mol), ((0, 0),)
    rw = Chem.RWMol(mol)
    for s1, s2 in ms:
        for i in (s1, s2):
            a = rw.GetAtomWithIdx(i); a.SetAtomicNum(6); a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    m = rw.GetMol()
    try: Chem.SanitizeMol(m)
    except Exception: return None
    return Chem.MolToSmiles(m), ((0, len(ms)),)


RULES = {"RUN": nf_run, "UNSAT": nf_unsat, "XCO": nf_xco, "YCO": nf_yco, "DEOXO": nf_deoxo, "SS": nf_ss}


def diff_tokens(ta, tb, numeric):
    """Return (changes, n_unchanged) where changes = list of (a_val, b_val) for tokens that differ, aligned per rank class
    (sorted values within a class). None if token multisets are incompatible (different rank classes)."""
    ga = collections.defaultdict(list); gb = collections.defaultdict(list)
    for r, v in ta: ga[r].append(v)
    for r, v in tb: gb[r].append(v)
    if ga.keys() != gb.keys():
        # DEOXO/ SS keys may legitimately have token sets on different classes (B has fewer carbonyls)
        return None
    ch = []; unch = 0
    for r in ga:
        a = sorted(ga[r]); b = sorted(gb[r])
        if len(a) != len(b): return None
        for x, y in zip(a, b):
            if x == y: unch += 1
            else: ch.append((x, y))
    return ch, unch


def classify(rule, ta, tb):
    """returns dict(cls, start, nsites, ntok, orient_swap) or None"""
    if rule == "RUN":
        d = diff_tokens(ta, tb, True)
        if d is None: return None
        ch, unch = d
        if not ch: return None
        deltas = {y - x for x, y in ch}
        if len(deltas) != 1 or len({x // 100 for x, y in ch}) != 1: return None
        dl = deltas.pop()
        if dl == 0 or abs(dl) > 3: return None
        # token type from isotope can't be read here: carried in key; caller supplies via rank class -> use typ arg
        return dict(delta=dl, start=min(min(x, y) for x, y in ch) % 100, typ="T" if ch[0][0] // 100 == 1 else "I",
                    nsites=len(ch), ntok=len(ch) + unch)
    if rule == "UNSAT":
        dl = tb[0][1] - ta[0][1]
        if dl == 0 or abs(dl) > 3: return None
        return dict(delta=dl, start=min(ta[0][1], tb[0][1]), nsites=abs(dl), ntok=1)
    if rule == "SS":
        dl = tb[0][1] - ta[0][1]
        if dl == 0 or abs(dl) > 3: return None
        return dict(delta=dl, start=min(ta[0][1], tb[0][1]), nsites=abs(dl), ntok=max(ta[0][1], tb[0][1]))
    if rule in ("XCO", "YCO"):
        d = diff_tokens(ta, tb, False)
        if d is None: return None
        ch, unch = d
        if not ch: return None
        maps = {tuple(c) for c in ch}          # ORDERED (x from A, y from B): a positional isomer (NH->O at one site, O->NH at another)
        if len(maps) != 1: return None       # has two different mappings and is rejected (c15 audit found one such pair)
        return dict(maps=tuple(sorted(list(maps)[0])), nsites=len(ch), ntok=len(ch) + unch, ch=ch)
    if rule == "DEOXO":
        ca = collections.Counter(v for _, v in ta); cb = collections.Counter(v for _, v in tb)
        ra = ca - cb; rb = cb - ca
        if (ra and rb) or not (ra or rb): return None
        rem = ra or rb
        if len(rem) != 1: return None
        return dict(maps=(list(rem)[0],), nsites=sum(rem.values()), ntok=max(len(ta), len(tb)), a_has_more=bool(ra))
    return None


def run_typ(key):
    """T/I composition of tokens is carried by the rank classes; for labelling we only need the dominant isotope of the
    changed token, recovered by counting Xe isotopes in the key is ambiguous -> label by presence."""
    return None


def main():
    t0 = time.time()
    cb = collections.defaultdict(set); mols = set()
    for arm in ("vitro", "vivo"):
        d = c_common.rows(arm)
        for b, ms in d.groupby("block").mol.unique().items():
            for s in ms: cb[s].add((arm, b))
            mols |= set(ms)
    mols = sorted(mols)
    print("molecules", len(mols), flush=True)
    out = []
    for rule, fn in RULES.items():
        groups = collections.defaultdict(list)
        nfail = 0
        for s in mols:
            m = Chem.MolFromSmiles(s)
            try: r = fn(m)
            except Exception as e: r = None; nfail += 1
            if r is None: continue
            groups[r[0]].append((s, r[1]))
        npair = 0
        for key, lst in groups.items():
            if len(lst) < 2: continue
            if len(lst) > 4000: continue
            for (sa, ta), (sb, tb) in itertools.combinations(lst, 2):
                if not (cb[sa] & cb[sb]): continue
                if ta == tb: continue
                c = classify(rule, ta, tb)
                if c is None: continue
                rec = dict(rule=rule, molA=sa, molB=sb, key=key, nsites=c["nsites"], ntok=c["ntok"])
                if rule in ("RUN", "UNSAT", "SS"):
                    dl = c["delta"]
                    # for RUN need token type: look at isotope of the changed rank class -> recorded in key; find via ta ranks
                    if dl > 0: rec.update(molL=sa, molE=sb, delta=dl)
                    else: rec.update(molL=sb, molE=sa, delta=-dl)
                    rec["start"] = c["start"]; rec["label"] = f"{rule}{('_' + c['typ']) if rule == 'RUN' else ''} {abs(dl):+d}"
                else:
                    a, b = c["maps"] if len(c["maps"]) == 2 else (c["maps"][0], "")
                    if rule == "DEOXO":
                        # molecule with MORE carbonyls is 'L' (carbonyl present); E = deoxo form
                        if c["a_has_more"]: rec.update(molL=sa, molE=sb)
                        else: rec.update(molL=sb, molE=sa)
                        rec["label"] = f"DEOXO {c['maps'][0]}"
                    else:
                        # c['ch'] holds (x,y) with x from A, y from B; orient by lexicographic order of values
                        x, y = c["ch"][0]
                        lo, hi = sorted((x, y))
                        if x == lo: rec.update(molL=sa, molE=sb)
                        else: rec.update(molL=sb, molE=sa)
                        rec["label"] = f"{rule} {lo}>>{hi}"
                    rec["delta"] = 0; rec["start"] = -1
                out.append(rec); npair += 1
        print(rule, "keys", len(groups), "pairs", npair, "fails", nfail, round(time.time() - t0), flush=True)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(p3lib.OUT, "c02_pairs_nf.csv.gz"), index=False, compression="gzip")
    print(df.groupby(["rule", "label", "nsites"]).size().to_string())


if __name__ == "__main__":
    main()
