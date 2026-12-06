"""Stream Q shared helpers: amine head-class definitions, head-fragment single-cut engine, lab-level meta tools.
Own module (p3lib/p3feat/p3meta untouched).  Everything is a graph computation on IL_SMILES (RDKit 2025.9.6).

HEAD CLASS = classification of an amine *site* by its local environment:
  * substituents on N are 'decorations' if the branch is a small acyclic group (Me, Et, nPr, iPr, nBu, iBu, sBu,
    hydroxyethyl HE, hydroxypropyl, methoxyethyl MOE); anything else (longer chain, carbonyl-bearing, a dummy atom
    of a cut fragment, ring continuing past N) is an ATTACHMENT (ATT = linker toward the lipid core).
  * ring N: classed by ring size/composition (pyrrolidine, piperidine, 4-methylpiperidine, piperazine + the other
    N's substituent, morpholine, thiomorpholine, azepane, ...)
  * acyclic N: NMe2, NEt2, NPr2, NBu2, NMeEt, N(HE)2, NMe(HE), NEt(HE), NH-R, NH2 ...
  * aromatic basic N: imidazole, benzimidazole, pyridine ...; quaternary: quat, imidazolium.
A site with <=1 ATT is a TERMINAL head; >=2 ATT is a CORE (branching) N, e.g. the N of a bis-acrylate Michael adduct.
"""
import os, sys, re, functools, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
import p3lib, p3meta

RES = p3lib.OUT
P = Chem.MolFromSmarts
BASIC_N = P("[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O]);!$(N#*);!$(N=*);!$([N]-C=C-C=O)]")
QUAT = P("[N+;X4;H0;!$(N-[O-])]")
IMIDAZOLIUM = P("[n+;X3]")
AROM_N_BASIC = P("[nX2]")
GUAN = P("[NX3]C(=[NX2;!$(N-C=O)])[NX3]")
AMIDINE = P("[NX3;!$(N-C=O)]-[CX3;!$(C-[O,S])]=[NX2;!$(N-C=O)]")

# ---------------------------------------------------------------- branch classification
SMALL = {}   # filled below by self-calibration on reference amines


def _branch_atoms(m, n, nb):
    """atoms reachable from nb without passing n (None if the branch loops back to n, i.e. nb shares a ring with n)"""
    seen = {nb}; st = [nb]
    while st:
        u = st.pop()
        for x in m.GetAtomWithIdx(u).GetNeighbors():
            v = x.GetIdx()
            if v == n:
                if u != nb:
                    return None  # ring closure through another path
                continue
            if v not in seen:
                seen.add(v); st.append(v)
    return seen


def branch_key(m, n, nb, maxatoms=4):
    """canonical key of the branch hanging off N through nb: rooted fragment SMILES, or 'ATT'."""
    if m.GetBondBetweenAtoms(n, nb).IsInRing():
        return "RING"
    at = _branch_atoms(m, n, nb)
    if at is None or len(at) > maxatoms:
        return "ATT"
    if any(m.GetAtomWithIdx(i).GetAtomicNum() == 0 for i in at):
        return "ATT"
    if any(m.GetAtomWithIdx(i).GetIsAromatic() or m.GetAtomWithIdx(i).IsInRing() for i in at):
        return "ATT"
    # rooted: temporarily tag root
    rw = Chem.RWMol(m)
    rw.GetAtomWithIdx(nb).SetIsotope(99)
    s = Chem.MolFragmentToSmiles(rw, atomsToUse=sorted(at), canonical=True)
    return SMALL.get(s, "ATT")


def _calibrate():
    refs = {"Me": "CN(C)C", "Et": "CCN(C)C", "nPr": "CCCN(C)C", "iPr": "CC(C)N(C)C", "nBu": "CCCCN(C)C",
            "iBu": "CC(C)CN(C)C", "sBu": "CCC(C)N(C)C", "HE": "OCCN(C)C", "HP": "OCCCN(C)C", "MOE": "COCCN(C)C",
            "HM": "OCN(C)C", "tBu": "CC(C)(C)N(C)C", "Allyl": "C=CCN(C)C"}
    for name, smi in refs.items():
        m = Chem.MolFromSmiles(smi)
        # find the N and the neighbour whose branch is the reference (the one that is not a methyl of NMe2)
        n = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "N"][0]
        for nbr in m.GetAtomWithIdx(n).GetNeighbors():
            at = _branch_atoms(m, n, nbr.GetIdx())
            if name == "Me":
                cand = at
            else:
                cand = at if len(at) > 1 else None
            if cand is None:
                continue
            rw = Chem.RWMol(m); rw.GetAtomWithIdx(nbr.GetIdx()).SetIsotope(99)
            s = Chem.MolFragmentToSmiles(rw, atomsToUse=sorted(cand), canonical=True)
            SMALL.setdefault(s, name)
            break


_calibrate()
ALKYL = {"Me", "Et", "nPr", "iPr", "nBu", "iBu", "sBu", "tBu", "Allyl"}
ALKYL_LINEAR = {"Me": 1, "Et": 2, "nPr": 3, "nBu": 4}


# ---------------------------------------------------------------- site classification
def ring_of(m, n):
    ri = m.GetRingInfo()
    rings = [r for r in ri.AtomRings() if n in r]
    return rings


def ring_name(m, ring, n):
    """name the saturated ring containing N; returns (name, other_N_idx or None)"""
    els = [m.GetAtomWithIdx(i) for i in ring]
    size = len(ring)
    comp = sorted(a.GetSymbol() for a in els)
    arom = any(a.GetIsAromatic() for a in els)
    if arom:
        return None, None
    sym = "".join(comp)
    hetero = [a for a in els if a.GetSymbol() != "C"]
    if size == 5 and sym == "CCCCN":
        return "pyrrolidine", None
    if size == 6 and sym == "CCCCCN":
        return "piperidine", None
    if size == 4 and sym == "CCCN":
        return "azetidine", None
    if size == 7 and sym == "CCCCCCN":
        return "azepane", None
    if size == 8 and sym == "CCCCCCCN":
        return "azocane", None
    if size == 6 and sym == "CCCCNN":
        ns = [a.GetIdx() for a in hetero]
        pos = [ring.index(i) for i in ns]
        if abs(pos[0] - pos[1]) == 3:
            other = [i for i in ns if i != n]
            return "piperazine", (other[0] if other else None)
        return "diazine_other", None
    if size == 6 and sym == "CCCCNO":
        return "morpholine", None
    if size == 6 and sym == "CCCCNS":
        s = [a for a in hetero if a.GetSymbol() == "S"][0]
        dg = s.GetDegree()          # heavy-atom neighbours: 2 thioether, 3 sulfoxide, 4 sulfone
        return ("thiomorpholine_dioxide" if dg >= 4 else ("thiomorpholine_oxide" if dg == 3 else "thiomorpholine")), None
    if size == 7 and sym == "CCCCCNN":
        return "homopiperazine", None
    if size >= 12 and sym.count("N") >= 3:
        return "polyaza_macrocycle", None
    return f"ring{size}_{sym}", None


def exo_subs(m, atom_idx, ring):
    """list of (key, neighbour_idx) for non-ring-member neighbours of atom_idx"""
    out = []
    for nb in m.GetAtomWithIdx(atom_idx).GetNeighbors():
        if nb.GetIdx() in ring:
            continue
        out.append((branch_key(m, atom_idx, nb.GetIdx()), nb.GetIdx()))
    return out


def N_other_sub_class(m, other, ring):
    """(keys, neighbour idx) of the non-ring substituents on the second N of a piperazine"""
    a = m.GetAtomWithIdx(other)
    subs = []
    for nb in a.GetNeighbors():
        if nb.GetIdx() in ring:
            continue
        if nb.GetIsAromatic():
            subs.append(("aryl", nb.GetIdx()))
        elif any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(nb).GetSymbol() in "OS" for b in nb.GetBonds()):
            subs.append(("acyl", nb.GetIdx()))
        else:
            subs.append((branch_key(m, other, nb.GetIdx()), nb.GetIdx()))
    subs += [("H", None)] * a.GetTotalNumHs()
    return subs


def _deco_atoms(m, head_atom, nb):
    return _branch_atoms(m, head_atom, nb) or set()


def site_info(m, n):
    """classify amine site N (sp3 basic N per BASIC_N). returns dict(cls, kind, n_att, ring, link, deco,
    head_atoms, att_bond=(head_atom, outside_atom) or None)"""
    a = m.GetAtomWithIdx(n)
    rings = ring_of(m, n)
    nH = a.GetTotalNumHs()
    if rings:
        if len(rings) > 1:
            return dict(cls="bicyclic_N", kind="ring", n_att=None, ring=None, link="?", deco=[], head_atoms=None, att_bond=None)
        ring = rings[0]
        nm, other = ring_name(m, ring, n)
        if nm is None:
            return dict(cls="aromatic_ring_N?", kind="ring", n_att=None, ring=None, link="?", deco=[], head_atoms=None, att_bond=None)
        head = set(ring)
        att_bonds = []
        decos = {}
        # exocyclic on ring N
        exo_n = exo_subs(m, n, ring) + [("H", None)] * nH
        for k, nb in exo_n:
            if k == "ATT":
                att_bonds.append((n, nb))
            elif nb is not None:
                head |= _deco_atoms(m, n, nb)
        link = "N" if any(k == "ATT" for k, _ in exo_n) else ("NH" if any(k == "H" for k, _ in exo_n) else "Cring")
        csubs = []
        for i in ring:
            if i == n or (other is not None and i == other):
                continue
            if m.GetAtomWithIdx(i).GetSymbol() != "C":
                continue
            for k, nb in exo_subs(m, i, ring):
                if k == "ATT":
                    att_bonds.append((i, nb))
                else:
                    csubs.append(((ring.index(i) - ring.index(n)) % len(ring), k))
                    head |= _deco_atoms(m, i, nb)
        for i in ring:
            if m.GetAtomWithIdx(i).GetSymbol() in ("S", "O"):
                for nb in m.GetAtomWithIdx(i).GetNeighbors():
                    if nb.GetIdx() not in ring:
                        head.add(nb.GetIdx())
        cls = nm
        if nm == "piperidine" and csubs:
            if len(csubs) == 1 and csubs[0][1] == "Me" and csubs[0][0] == 3:
                cls = "4-methylpiperidine"
            elif len(csubs) == 1 and csubs[0][1] == "Me":
                cls = "2/3-methylpiperidine"
            elif all(s == "Me" for p, s in csubs):
                cls = "dimethylpiperidine"
            else:
                cls = "piperidine_Csub"
        elif nm in ("pyrrolidine", "morpholine", "azepane") and csubs:
            cls = nm + "_Csub"
        if nm == "piperazine" and other is not None:
            sB = N_other_sub_class(m, other, ring)
            sA = exo_n
            att_here = sum(1 for k, _ in sA if k == "ATT")
            att_there = sum(1 for k, _ in sB if k == "ATT")
            if att_here + att_there + sum(1 for b in att_bonds if b[0] not in (n,)) >= 2:
                cls = "piperazine_bridge"
            else:
                o = sB if att_here >= 1 else sA
                oc = [k for k, _ in o if k != "ATT"]
                nm2 = oc[0] if oc else "H"
                cls = {"Me": "N-methylpiperazine", "HE": "N-hydroxyethylpiperazine", "H": "piperazine_NH",
                       "Et": "N-ethylpiperazine", "acyl": "N-acylpiperazine", "aryl": "N-arylpiperazine"}.get(nm2, "N-alkylpiperazine_other")
                for k, nb in sB:
                    if nb is not None and k not in ("ATT", "aryl", "acyl", "H"):
                        head |= _deco_atoms(m, other, nb)
                    elif nb is not None and k in ("aryl", "acyl"):
                        head |= _branch_atoms(m, other, nb) or set()
                head.add(other)
        n_att = len(att_bonds)
        if link == "Cring" and cls in ("pyrrolidine", "piperidine", "morpholine", "azepane"):
            cls = cls + "(C-linked)"
        elif link == "Cring":
            cls = cls + "(C-linked)"
        return dict(cls=cls, kind="ring", n_att=n_att, ring=ring, link=link, deco=[], head_atoms=head,
                    att_bond=att_bonds[0] if len(att_bonds) == 1 else None)
    subs = []
    head = {n}
    att_bonds = []
    for nb in a.GetNeighbors():
        k = branch_key(m, n, nb.GetIdx())
        subs.append(k)
        if k == "ATT":
            att_bonds.append((n, nb.GetIdx()))
        else:
            head |= _deco_atoms(m, n, nb.GetIdx())
    subs += ["H"] * nH
    n_att = sum(1 for s in subs if s == "ATT")
    deco = sorted(s for s in subs if s not in ("ATT", "H"))
    if nH == 2:
        cls = "NH2"
    elif nH == 1:
        if n_att >= 2:
            cls = "coreNH"
        else:
            d = deco[0] if deco else "?"
            cls = "NH-" + ("HE" if d == "HE" else ("alkyl" if d in ALKYL else d))
    else:
        if n_att >= 3:
            cls = "coreN3"
        elif n_att == 2:
            cls = "coreN(R=" + (deco[0] if deco else "?") + ")"
        elif n_att == 1:
            d = deco
            if len(d) == 2:
                x, y = d
                if x == y and x in ("Me", "Et", "nPr", "nBu", "iPr"):
                    cls = {"Me": "NMe2", "Et": "NEt2", "nPr": "NPr2", "nBu": "NBu2", "iPr": "N(iPr)2"}[x]
                elif x == y == "HE":
                    cls = "N(HE)2"
                elif "HE" in d:
                    o = [t for t in d if t != "HE"][0]
                    cls = {"Me": "NMe(HE)", "Et": "NEt(HE)"}.get(o, "N(HE)(alkyl_other)")
                elif "HP" in d or "MOE" in d:
                    cls = "N(ether/hydroxypropyl)"
                elif set(d) <= {"Me", "Et"}:
                    cls = "NMeEt"
                elif all(t in ALKYL for t in d):
                    cls = "N(alkyl)2_other"
                else:
                    cls = "N(other)2"
            else:
                cls = "N_att1_other"
        elif n_att == 0:
            cls = "N_noATT"
        else:
            cls = "N?"
    return dict(cls=cls, kind="acyc", n_att=n_att, ring=None, link="N" if n_att else "-", deco=deco, head_atoms=head,
                att_bond=att_bonds[0] if len(att_bonds) == 1 else None)


def arom_site_classes(m):
    """aromatic / non-sp3 basic nitrogens, one entry per ring system"""
    out = []
    ri = m.GetRingInfo()
    for (n,) in m.GetSubstructMatches(AROM_N_BASIC):
        rs = [r for r in ri.AtomRings() if n in r and all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
        if not rs:
            continue
        r = rs[0]
        nn = sum(1 for i in r if m.GetAtomWithIdx(i).GetSymbol() == "N")
        fused = any(len(set(r2) & set(r)) >= 2 for r2 in ri.AtomRings() if r2 != r)
        adj = any(m.GetBondBetweenAtoms(i, j) is not None for i in r for j in r if i < j
                  and m.GetAtomWithIdx(i).GetSymbol() == "N" and m.GetAtomWithIdx(j).GetSymbol() == "N")
        if len(r) == 5 and nn == 2 and adj:
            c = "pyrazole_indazole"
        elif len(r) == 5 and nn == 2:
            c = "benzimidazole" if fused else "imidazole"
        elif len(r) == 5 and nn == 3:
            c = "triazole"
        elif len(r) == 6 and nn == 1:
            c = "quinoline/isoquinoline" if fused else "pyridine"
        elif len(r) == 6 and nn >= 2:
            c = "diazine"
        else:
            c = "arom_N_other"
        out.append((n, c, tuple(r)))
    return out


def aniline_count(m):
    return len(m.GetSubstructMatches(P("[NX3;!$(N-C=O);!$(N-S(=O)=O)]-a")))


def amine_sites(m):
    """all basic amine-ish sites: list of dict(n, cls, kind, n_att, ring,...) ; sp3 sites merged per ring (piperazine counted once)"""
    sites = []
    seen_rings = set()
    for (n,) in m.GetSubstructMatches(BASIC_N):
        s = site_info(m, n)
        s["n"] = n
        if s["kind"] == "ring" and s["ring"] is not None:
            rk = tuple(sorted(s["ring"]))
            if s["cls"].startswith("N-") and "piperazine" in s["cls"] or s["cls"] in ("piperazine_NH", "piperazine_bridge") or s["cls"].endswith("piperazine_other"):
                # both piperazine N's appear as sites; keep the one whose class is non-bridge, once per ring
                if rk in seen_rings:
                    continue
                seen_rings.add(rk)
            elif s["cls"] == "diazine_other":
                pass
        sites.append(s)
    for n, c, r in arom_site_classes(m):
        sites.append(dict(n=n, cls=c, kind="arom", n_att=None, ring=r, link="-", deco=[]))
    for (n,) in m.GetSubstructMatches(QUAT):
        sites.append(dict(n=n, cls="quaternary", kind="quat", n_att=None, ring=None, link="-", deco=[]))
    for (n,) in m.GetSubstructMatches(IMIDAZOLIUM):
        sites.append(dict(n=n, cls="imidazolium", kind="quat", n_att=None, ring=None, link="-", deco=[]))
    return sites


def terminal_core(sites):
    """split sp3 sites into TERMINAL heads (<=1 ATT) and CORE N (>=2 ATT)"""
    term, core = [], []
    for s in sites:
        if s["kind"] in ("arom", "quat"):
            term.append(s)
        elif s["cls"].startswith("core") or s["cls"] == "piperazine_bridge" or (s["n_att"] is not None and s["n_att"] >= 2):
            core.append(s)
        else:
            term.append(s)
    return term, core


def head_label(sites):
    """one label for the fragment/lipid: single terminal class, or polyamine descriptor."""
    term, core = terminal_core(sites)
    sp3 = [s for s in term if s["kind"] in ("ring", "acyc")]
    if len(term) == 1:
        return term[0]["cls"]
    if len(term) == 0:
        return "noterm"
    return "multi(" + "+".join(sorted(s["cls"] for s in term)) + ")"


# ---------------------------------------------------------------- attachment modes
def attach_mode(m, n, ring=None):
    """how the amine site N is connected to the lipid core: nearest carbonyl/hydroxyl/heteroatom pattern along the
    N-alkyl path (pattern atoms must not belong to the site's own ring)."""
    pats = [
        ("michael_acyl", "[N]-[CH2]-[CH2]-C(=O)[O,N]"),
        ("amino_alcohol", "[N]-[CH2,CH]-[CH]([OH])"),
        ("alpha_aminoacyl", "[N]-[CX4]-C(=O)[O,N]"),
        ("aminoethyl_amide", "[N]-[CH2]-[CH2]-[N;$(N-C=O)]"),
        ("aminopropyl_amide", "[N]-[CH2]-[CH2]-[CH2]-[N;$(N-C=O)]"),
        ("aminoethyl_ester", "[N]-[CH2]-[CH2]-[O;$(O-C=O)]"),
        ("aminopropyl_ester", "[N]-[CH2]-[CH2]-[CH2]-[O;$(O-C=O)]"),
        ("aminoalkyl_ether", "[N]-[CH2]-[CH2]-[O;!$(O-C=O)]"),
        ("aminopropyl_acyl", "[N]-[CH2]-[CH2]-[CH2]-C(=O)[O,N]"),
    ]
    rs = set(ring) if ring else set()
    for name, sm in pats:
        q = P(sm)
        for mt in m.GetSubstructMatches(q):
            if mt[0] == n and not (set(mt[1:]) & rs):
                return name
    return "alkyl/other"


# ---------------------------------------------------------------- head-fragment single-cut engine
MAX_HEAD = 16     # heavy atoms
MIN_CORE = 20


def cuts(smi):
    """enumerate single acyclic-bond cuts giving (core_key, head_key, n_core_atoms, head_atoms). Head must contain >=1 N
    or the cut bond must touch an N (core-N with R-group); core must keep >= MIN_CORE heavy atoms."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    out = []
    N = m.GetNumHeavyAtoms()
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if m.GetAtomWithIdx(u).GetDegree() < 2 and m.GetAtomWithIdx(v).GetDegree() < 2:
            continue
        # side sizes via BFS
        for a0, a1 in ((u, v), (v, u)):
            # head side = atoms reachable from a1 not through a0
            seen = {a1}; st = [a1]
            while st:
                x = st.pop()
                for nb in m.GetAtomWithIdx(x).GetNeighbors():
                    y = nb.GetIdx()
                    if y == a0 and x == a1:
                        continue
                    if y not in seen:
                        seen.add(y); st.append(y)
            if a0 in seen:
                continue
            if len(seen) > MAX_HEAD or N - len(seen) < MIN_CORE:
                continue
            hasN = any(m.GetAtomWithIdx(i).GetSymbol() == "N" for i in seen)
            touchN = m.GetAtomWithIdx(a0).GetSymbol() == "N"
            if not (hasN or touchN):
                continue
            em = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            frags = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
            hs = hc = None
            for fr in frags:
                if a1 in fr:
                    hs = fr
                if a0 in fr:
                    hc = fr
            hsm = Chem.MolFragmentToSmiles(em, atomsToUse=list(hs), canonical=True)
            csm = Chem.MolFragmentToSmiles(em, atomsToUse=list(hc), canonical=True)
            out.append((csm, hsm, N - len(seen), len(seen)))
    return out


@functools.lru_cache(maxsize=None)
def frag_mol(fs):
    m = Chem.MolFromSmiles(fs, sanitize=False)
    if m is None:
        return None
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
    except Exception:
        pass
    return m


@functools.lru_cache(maxsize=None)
def frag_class(fs):
    """classification of a head fragment (with [*] attachments). returns (label, n_term, n_core, spacer, dist_list)"""
    m = Chem.MolFromSmiles(fs)
    if m is None:
        return ("unparsed", 0, 0, None, ())
    sites = amine_sites(m)
    term, core = terminal_core(sites)
    # spacer: bonds from the dummy to the nearest terminal sp3 site N
    dums = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    dm = Chem.GetDistanceMatrix(m)
    sp = None
    if dums and term:
        sp = int(min(dm[d][s["n"]] for d in dums for s in term))
    nn = sorted(int(dm[a["n"]][b["n"]]) for a, b in itertools.combinations(sites, 2)) if len(sites) > 1 else []
    if not sites:
        # R-group head (no basic N): name by composition
        key = "R:" + fs
        return (key, 0, 0, sp, tuple(nn))
    lab = head_label(sites)
    return (lab, len(term), len(core), sp, tuple(nn))


# ---------------------------------------------------------------- statistics helpers
def dl(z, v):
    """DerSimonian-Laird random effects; returns mu, se, tau2, I2, k"""
    z = np.asarray(z, float); v = np.asarray(v, float)
    k = len(z)
    if k == 1:
        return z[0], np.sqrt(v[0]), 0.0, 0.0, 1
    mu, se, tau2, I2 = p3meta.re_meta(z, v)
    return mu, se, tau2, I2, k


def hksj(z, v):
    """Hartung-Knapp-Sidik-Jonkman CI (t with k-1 df, at least as wide as Wald)"""
    z = np.asarray(z, float); v = np.asarray(v, float); k = len(z)
    mu, se, tau2, I2 = p3meta.re_meta(z, v)
    if k < 2:
        return mu, se, np.nan, np.nan, tau2, I2
    w = 1 / (v + tau2)
    q = np.sum(w * (z - mu) ** 2) / (k - 1)
    se_h = np.sqrt(max(q, 1.0) / np.sum(w))
    t = stats.t.ppf(0.975, k - 1)
    return mu, se_h, mu - t * se_h, mu + t * se_h, tau2, I2


# ---------------------------------------------------------------- head slots (the unit of a head swap)
def _ring_system(m, r):
    """aromatic ring system containing ring r (fused aromatic rings merged)"""
    ri = m.GetRingInfo()
    sysat = set(r)
    ch = True
    while ch:
        ch = False
        for r2 in ri.AtomRings():
            if set(r2) & sysat and not set(r2) <= sysat and all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r2):
                sysat |= set(r2); ch = True
    return sysat


def slots(m):
    """head slots of a lipid: each is a (head atoms, attachment bond) such that cutting the bond removes exactly the head.
    kind: 'term' terminal amine head; 'coreR' small R-group on a branching N (2 ATT + 1 decoration); 'arom' aromatic N head."""
    out = []
    for s in amine_sites(m):
        kind = s["kind"]
        if kind == "quat":
            continue
        if kind == "arom":
            sysat = _ring_system(m, s["ring"])
            att = []
            head = set(sysat)
            for i in sysat:
                for nb in m.GetAtomWithIdx(i).GetNeighbors():
                    j = nb.GetIdx()
                    if j in sysat:
                        continue
                    k = branch_key(m, i, j)
                    if k == "ATT":
                        att.append((i, j))
                    else:
                        head |= _deco_atoms(m, i, j)
            if len(att) != 1:
                continue
            out.append(dict(cls=s["cls"], kind="term", head=head, att=att[0], n=s["n"], link="arom", site=s))
            continue
        if s["cls"] == "piperazine_bridge" or s["cls"].startswith("bicyclic") or s["n_att"] is None:
            continue
        if s["kind"] == "acyc" and s["n_att"] == 2 and len(s["deco"]) == 1 and m.GetAtomWithIdx(s["n"]).GetTotalNumHs() == 0:
            n = s["n"]
            for nb in m.GetAtomWithIdx(n).GetNeighbors():
                if branch_key(m, n, nb.GetIdx()) != "ATT":
                    br = _branch_atoms(m, n, nb.GetIdx())
                    out.append(dict(cls="cN(R=" + s["deco"][0] + ")", kind="coreR", head=set(br), att=(nb.GetIdx(), n), n=n, link="coreN", site=s))
            continue
        if s["n_att"] == 1 and s["att_bond"] is not None and not s["cls"].startswith("core") and s["cls"] not in ("N_att1_other", "N_noATT", "N?"):
            out.append(dict(cls=s["cls"], kind="term", head=set(s["head_atoms"]), att=s["att_bond"], n=s["n"], link=s["link"], site=s))
        elif s["n_att"] == 1 and s["att_bond"] is not None and s["cls"] in ("N_att1_other",):
            out.append(dict(cls=s["cls"], kind="term", head=set(s["head_atoms"]), att=s["att_bond"], n=s["n"], link=s["link"], site=s))
    return out


def slot_keys(m, sl):
    """core key (everything but the head, dummy at the attachment) and head key (head with dummy). None if the cut
    does not isolate exactly the head."""
    h, o = sl["att"]
    b = m.GetBondBetweenAtoms(h, o)
    if b is None or b.IsInRing():
        return None
    em = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
    frs = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
    hs = [f for f in frs if h in f]
    cs = [f for f in frs if o in f]
    if len(hs) != 1 or len(cs) != 1 or hs[0] == cs[0]:
        return None
    hatoms = {i for i in hs[0] if i < m.GetNumAtoms()}
    if hatoms != sl["head"]:
        return None
    return (Chem.MolFragmentToSmiles(em, atomsToUse=list(cs[0]), canonical=True),
            Chem.MolFragmentToSmiles(em, atomsToUse=list(hs[0]), canonical=True), len(hatoms))
