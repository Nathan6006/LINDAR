"""Stream O fragment vocabularies (own code; RDKit 2025.9.6). One function per vocabulary; each returns
{key: count} for one molecule plus {key: human-readable name}. All molecules are the FLAT (stereo-stripped)
parent structures, because stereo variants are collapsed within a block in stream O.

Vocabularies (tag : description)
  M1, M2  : Morgan environments radius 1 / 2 (unhashed sparse count fp; key=bit id; name = rooted environment SMILES)
  BRICS   : fragments from BRICS.BreakBRICSBonds (labelled dummies);  BRICSg : same with dummy labels erased
  RECAP   : leaf fragments from simultaneous cleavage at all RECAP bond types (own implementation, see comment; RDKit's hierarchical RecapDecompose is exponential)
  FG      : functional-group SMARTS library (counts of unique matches)
  TM      : tail motifs from graph analysis of acyclic carbon 'tail domains' (definition below)
  HEAD    : head cores = non-tail remainder after cutting every tail domain off (dummy '*' at the cut)
  TAIL    : tail cores = each tail domain with '*' at its attachments

Tail domain (same definition as p3feat.chains, written atom-level here): a connected acyclic carbon-only component
with >=1 methyl end (carbon of total heavy degree 1) and >=6 carbons. Anchors = domain carbons with >=1 heavy
neighbour outside the domain (heteroatom or ring atom). L(end) = number of carbons on the path from a methyl end to the
NEAREST anchor, anchor inclusive (acyl chains therefore count the carbonyl carbon: lauroyl = 12; alkoxy chains count the
O-CH2: dodecyl = 12). Double-bond position Delta = carbons from anchor (anchor = 1) to the nearer sp2 carbon;
omega = carbons from the methyl end (methyl = 1) to the nearer sp2 carbon.
"""
import os, sys
from collections import Counter, defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Recap, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------- FG library
P = Chem.MolFromSmarts
_AM = "[NX3;!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O])]"      # basic-ish aliphatic amine N
FG_DEFS = [
    # esters, amides and other linkers
    ("ester", "[CX3](=O)[OX2][#6]"), ("ester_acyclic", "[CX3;!R](=O)[OX2;!R][#6]"), ("lactone", "[CX3;R](=O)[OX2;R]"),
    ("enoate_(C=C-C(=O)O)", "[CX3]=[CX3][CX3](=O)[OX2]"), ("acrylate_terminal_(CH2=CH-C(=O)O)", "[CH2]=[CH][CX3](=O)[OX2]"),
    ("acrylamide_(C=C-C(=O)N)", "[CX3]=[CX3][CX3](=O)[NX3]"),
    ("beta_amino_ester_(N-C-C-C(=O)O)", _AM + "[CX4][CX4][CX3](=O)[OX2][#6]"),
    ("beta_amino_amide_(N-C-C-C(=O)N)", _AM + "[CX4][CX4][CX3](=O)[NX3]"),
    ("alpha_amino_ester_(N-C-C(=O)O)", _AM + "[CX4][CX3](=O)[OX2][#6]"),
    ("gamma_amino_ester_(N-C-C-C-C(=O)O)", _AM + "[CX4][CX4][CX4][CX3](=O)[OX2][#6]"),
    ("aminoethyl_ester_(N-C-C-O-C(=O))", _AM + "[CX4][CX4][OX2][CX3](=O)[#6]"),
    ("aminopropyl_ester_(N-C-C-C-O-C(=O))", _AM + "[CX4][CX4][CX4][OX2][CX3](=O)[#6]"),
    ("ester_aryl_(C(=O)O-c)", "[CX3](=O)[OX2]c"), ("amide", "[CX3](=O)[NX3]"), ("amide_secondary", "[CX3](=O)[NX3;H1]"),
    ("amide_tertiary", "[CX3](=O)[NX3;H0]"), ("carbamate", "[NX3][CX3](=O)[OX2]"), ("urea", "[NX3][CX3](=O)[NX3]"),
    ("carbonate", "[OX2][CX3](=O)[OX2]"), ("thioester", "[CX3](=O)[SX2]"), ("thiourea", "[NX3][CX3](=S)[NX3]"),
    ("disulfide", "[SX2][SX2]"), ("thioether", "[SX2;!$(S-S)]([#6])[#6]"), ("thiol", "[SX2H]"), ("sulfonamide", "S(=O)(=O)[NX3]"),
    ("sulfone", "[#6]S(=O)(=O)[#6]"), ("sulfoxide", "[#6][SX3](=O)[#6]"), ("phosphate_or_phosphonate", "P(=O)"),
    ("ether_(non-ester,non-aryl)", "[OX2;!$(O-C=O);!$(O-a)]([CX4])[CX4]"), ("aryl_ether", "[OX2](c)[CX4]"),
    ("acetal/ketal", "[CX4]([OX2][#6])[OX2][#6]"), ("ketone", "[CX3](=O)([#6])[#6]"), ("aldehyde", "[CX3H1](=O)[#6]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"), ("epoxide", "C1OC1"), ("nitrile", "C#N"), ("azide", "N=[N+]=[N-]"),
    ("alkyne", "C#C"), ("terminal_alkyne", "[CH]#C"), ("peg_unit_(OCCOCCO)", "[OX2]CC[OX2]CC[OX2]"),
    ("ethylene_glycol_ether_(OCCO)", "[OX2][CH2][CH2][OX2]"),
    # hydroxyls and amino alcohols
    ("hydroxyl", "[OX2H][CX4]"), ("hydroxyl_primary", "[OX2H][CH2]"), ("hydroxyl_secondary", "[OX2H][CH1]"),
    ("hydroxyl_tertiary", "[OX2H][CX4;H0]"), ("phenol", "[OX2H]c"), ("diol_1,2", "[OX2H][CX4][CX4][OX2H]"),
    ("hydroxyethylamine_(N-C-C-OH)", _AM + "[CX4][CX4][OX2H]"), ("hydroxypropylamine_(N-C-C-C-OH)", _AM + "[CX4][CX4][CX4][OX2H]"),
    ("bis_hydroxyethylamine", _AM + "([CX4][CX4][OX2H])[CX4][CX4][OX2H]"),
    ("beta_hydroxy_amine_epoxide_opened_(N-CH2-CH(OH)-C)", _AM + "[CH2][CH1]([OX2H])[CX4]"),
    ("N-CH(C)-CH2-OH_(sec-alcohol,amine)", _AM + "[CX4][CH1]([OX2H])"),
    # amines
    ("primary_amine", "[NX3;H2][CX4]"), ("secondary_amine", "[NX3;H1]([CX4])[CX4]"),
    ("tertiary_amine_(non-amide)", "[NX3;H0;!$(N-C=[O,S,N]);!$(N-a);!$(N-S)]([CX4])([CX4])[CX4]"),
    ("quaternary_N+", "[NX4+]"), ("N-methyl_(amine)", _AM + "[CH3]"), ("N,N-dimethylamino", _AM.replace("[NX3;", "[NX3;H0;") + "([CH3])[CH3]"),
    ("N-methyl-N-alkyl_(not dimethyl)", "[NX3;H0;!$(N-C=O);!$(N-a)]([CH3])([CX4;!H3])[CX4;!H3]"),
    ("N-ethyl", _AM + "[CH2][CH3]"), ("N,N-diethylamino", "[NX3;H0;!$(N-C=O);!$(N-a)]([CH2][CH3])[CH2][CH3]"),
    ("N-isopropyl", _AM + "[CH1]([CH3])[CH3]"), ("N-hydroxyethyl_(any)", "[NX3;!$(N-C=O)][CH2][CH2][OX2H]"),
    ("dimethylaminoethyl_(Me2N-C-C)", "[CH3]N([CH3])[CX4][CX4]"), ("dimethylaminopropyl_(Me2N-C-C-C)", "[CH3]N([CH3])[CX4][CX4][CX4]"),
    ("dimethylaminoethyl_ester_(Me2N-C-C-O-C(=O))", "[CH3]N([CH3])[CX4][CX4][OX2]C(=O)"),
    ("dimethylamino-propanoate_(Me2N-C-C-C(=O)O)", "[CH3]N([CH3])[CX4][CX4]C(=O)O"),
    ("diamine_1,2_(N-C-C-N)", _AM + "[CX4][CX4]" + _AM), ("diamine_1,3_(N-C-C-C-N)", _AM + "[CX4][CX4][CX4]" + _AM),
    ("diamine_1,4_(N-C-C-C-C-N)", _AM + "[CX4][CX4][CX4][CX4]" + _AM),
    ("triamine_N-C-C-N-C-C-N", _AM + "[CX4][CX4]" + _AM + "[CX4][CX4]" + _AM),
    ("amine_(non-amide)_attached_to_3_CH2", "[NX3;H0;!$(N-C=O);!$(N-a)]([CH2])([CH2])[CH2]"),
    ("N_with_sec-alkyl_(N-CH(C)C)", _AM + "[CX4;H1]([#6])[#6]"),
    ("aniline_N", "[NX3;!$(N-C=O)]c"), ("amino_acid_like_N-C-C(=O)O-alkyl_on_tertiaryN", "[NX3;H0]([CX4])([CX4])[CX4][CX3](=O)[OX2]"),
    # rings / heterocycles
    ("piperazine", "N1CCNCC1"), ("N-methylpiperazine", "[CH3]N1CCN([#6])CC1"), ("N-alkylpiperazine_(N,N'-dialkyl)", "[CX4]N1CCN([CX4])CC1"),
    ("N-(2-aminoethyl)piperazine_motif", "N1CCN(CCN)CC1"), ("piperidine", "[NX3]1CCCCC1"), ("N-methylpiperidine", "[CH3][NX3]1CCCCC1"),
    ("4-aminopiperidine_(N1CCC(N)CC1)", "[NX3]1CCC([NX3])CC1"), ("4-substituted_piperidine", "[NX3]1CC[CH1]([#6,#7,#8])CC1"),
    ("pyrrolidine", "[NX3]1CCCC1"), ("N-methylpyrrolidine", "[CH3][NX3]1CCCC1"), ("morpholine", "N1CCOCC1"),
    ("N-methylmorpholine", "[CH3]N1CCOCC1"), ("thiomorpholine", "N1CCSCC1"), ("azepane_or_larger_N-ring", "[NX3;R]1CCCCC[C]1"),
    ("azetidine", "[NX3]1CCC1"), ("aziridine", "[NX3]1CC1"), ("homopiperazine", "N1CCNCCC1"), ("quinuclidine/bicyclic_amine", "[NX3;R2]"),
    ("imidazole", "c1cnc[nX3]1"), ("N-alkylimidazole", "[CX4]n1ccnc1"), ("imidazolium", "c1c[n+]c[nX3]1"), ("benzimidazole", "c1nc2ccccc2[nX3]1"),
    ("pyridine", "n1ccccc1"), ("pyridinium_or_arom_N+", "[n+]"), ("pyrimidine", "c1cncnc1"), ("triazole", "[#6]1:[#7]:[#7]:[#7]:[#6]1"),
    ("triazole_1,2,3", "c1cn[nX3]n1"), ("tetrazole", "c1nnn[nX3]1"), ("aromatic_N_any", "[n]"), ("thiazole", "c1cscn1"),
    ("indole", "c1ccc2[nX3]ccc2c1"), ("purine/pyrimidine_fused", "c1ncc2nc[nX3]c2n1"), ("guanidine", "[NX3]C(=[NX2])[NX3]"),
    ("guanidinium", "[NX3]C(=[NX3+])[NX3]"), ("amidine", "[CX3](=[NX2])[NX3]"), ("phenyl", "c1ccccc1"), ("benzyl", "[CH2;!R]c1ccccc1"),
    ("biphenyl_or_fused_aromatic", "c1ccc2ccccc2c1"), ("furan/thiophene", "[o,s]1cccc1"), ("cyclohexyl", "[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][CX4;R1]1"),
    ("cyclopentyl", "[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1]1"), ("cyclopropyl", "[CX4;R1]1[CX4;R1][CX4;R1]1"), ("cyclobutyl", "[CX4;R1]1[CX4;R1][CX4;R1][CX4;R1]1"),
    ("cyclohexene/cycloalkene", "[CX3;R]=[CX3;R]"), ("adamantane-like_(R3+)", "[CX4;R3]"), ("steroid-like_fused_4_ring", "[R]1[R][R]2[R]([R]1)[R][R][R]1[R]2[R][R][R]1"),
    ("macrocycle_(ring>=12)", "[r12,r13,r14,r15,r16,r17,r18,r19,r20]"), ("spiro_center", "[$([CX4;R2]);$(C(@*)(@*)(@*)@*)]"),
    # halogens
    ("fluorine", "F"), ("CF3", "C(F)(F)F"), ("CF2", "[CX4](F)F"), ("chlorine", "Cl"), ("bromine", "Br"), ("iodine", "I"),
    # alkyl branching and termini
    ("isopropyl_(CH(CH3)2)", "[CH1]([CH3])[CH3]"), ("tert-butyl", "[CX4]([CH3])([CH3])[CH3]"), ("gem-dimethyl_(C(CH3)2)_quaternary", "[CX4;H0]([CH3])[CH3]"),
    ("iso-terminal_(CH3)2CH-CH2", "[CH3][CH1]([CH3])[CH2]"), ("sec-alkyl_ester_(CH(CC)(CC)OC(=O))", "[CX4;H1]([CH2][CH2])([CH2][CH2])[OX2][CX3]=O"),
    ("sec-alkyl_ether_or_alcohol_or_amine_(CH(CC)(CC)X)", "[CX4;H1]([CH2][CH2])([CH2][CH2])[O,N,S]"),
    ("2-alkyl-branched_(X-CH2-CH(CH2)CH2)", "[O,N,S][CH2][CH1]([CH2][CH2])[CH2][CH2]"),
    ("3-alkyl-branched_(X-CH2-CH2-CH(C)C)", "[O,N,S][CH2][CH2][CH1]([CH2][CH2])[CH2][CH2]"),
    ("methyl-branch_on_chain_(CH(CH3)(CH2)CH2)", "[CH2][CH1]([CH3])[CH2]"), ("ethyl-branch_on_chain", "[CH2][CH1]([CH2][CH3])[CH2][CH2]"),
    ("phenyl-terminated_chain_(C4-Ph)", "[CH2;!R][CH2;!R][CH2;!R][CH2;!R]c1ccccc1"), ("cycloalkyl-terminated_chain_(C3-ring)", "[CH2;!R][CH2;!R][CH2;!R][CX4;R]"),
    ("vinyl_(C=C-H2_terminal)", "[CH2]=[CH1]"), ("alkene_any", "[CX3]=[CX3]"), ("alkene_disubstituted_internal", "[CH1;!R]=[CH1;!R]"),
    ("skipped_diene_(C=C-C-C=C)", "[CX3]=[CX3][CX4][CX3]=[CX3]"), ("conjugated_diene", "[CX3]=[CX3][CX3]=[CX3]"), ("allylic_ether/amine/ester_(C=C-C-X)", "[CX3]=[CX3][CX4][O,N]"),
    ("enol_ether/enamine", "[CX3]=[CX3][O,N]"), ("vinyl_ester", "[CX3]=[CX3][OX2][CX3]=O"),
    # heteroatoms in chains (in-tail heteroatoms: flanked by >=3 CH2 on a side)
    ("in-chain_thioether_(CH2)3-S-C", "[CH2][CH2][CH2][SX2;!$(S-S)][#6]"), ("in-chain_disulfide_(CH2)2-S-S-", "[CH2][CH2][SX2][SX2][CH2]"),
    ("in-chain_ether_(CH2)3-O-C", "[CH2][CH2][CH2][OX2;!$(O-C=O)][CX4]"), ("in-chain_ester_(CH2)3-C(=O)O-(CH2)3", "[CH2][CH2][CH2][CX3](=O)[OX2][CH2][CH2][CH2]"),
    ("in-chain_amide_(CH2)3-C(=O)N", "[CH2][CH2][CH2][CX3](=O)[NX3]"), ("in-chain_carbonate", "[CH2][CH2][OX2][CX3](=O)[OX2][CH2][CH2]"),
    ("in-chain_fluoro_(CH2)n-CF", "[CH2][CH2][CX4]([F])"), ("in-chain_ketone_(CH2)3C(=O)(CH2)3", "[CH2][CH2][CX3](=O)[CH2][CH2]"),
    ("N_in_chain_(CH2)3-N(R)-C", "[CH2][CH2][CH2][NX3;!$(N-C=O)]"),
    # two-fold motifs
    ("ester_and_amine_same_molecule", "[$([NX3]);!$(N-C=O)].[CX3](=O)[OX2][#6]"),
]
FG = [(n, P(s)) for n, s in FG_DEFS]
for n, p in FG:
    assert p is not None, n


def fg_counts(m):
    out = {}
    for n, p in FG:
        c = len(m.GetSubstructMatches(p))
        if c: out["FG:" + n] = c
    return out


# ---------------------------------------------------------------- Morgan environments
_gen = {r: rdFingerprintGenerator.GetMorganGenerator(radius=r, includeChirality=False) for r in (2,)}


def morgan_counts(m):
    gen = _gen[2]
    ao = rdFingerprintGenerator.AdditionalOutput(); ao.AllocateBitInfoMap()
    fp = gen.GetSparseCountFingerprint(m, additionalOutput=ao)
    bim = ao.GetBitInfoMap()
    nz = fp.GetNonzeroElements()
    out = {}; names = {}
    for bit, cnt in nz.items():
        occ = bim[bit]
        ai, r = occ[0]
        if r == 0: continue
        key = f"M{r}:{bit}"
        out[key] = cnt
        names[key] = (ai, r)          # resolved to SMILES by caller (needs mol)
    # resolve names only for the first occurrence each (cheap; caller dedups)
    nm = {}
    for key, (ai, r) in names.items():
        env = Chem.FindAtomEnvironmentOfRadiusN(m, r, ai)
        if not env: nm[key] = None; continue
        atoms = set()
        for b in env:
            bd = m.GetBondWithIdx(b); atoms.add(bd.GetBeginAtomIdx()); atoms.add(bd.GetEndAtomIdx())
        ra = m.GetAtomWithIdx(ai)
        desc = f"[{ra.GetSymbol()};D{ra.GetDegree()};H{ra.GetTotalNumHs()}{';R' if ra.IsInRing() else ''}{';arom' if ra.GetIsAromatic() else ''}{';+' if ra.GetFormalCharge() > 0 else ''}]"
        nm[key] = Chem.MolFragmentToSmiles(m, atomsToUse=sorted(atoms), bondsToUse=list(env), rootedAtAtom=ai, canonical=True) + " root=" + desc
    return out, nm


# ---------------------------------------------------------------- BRICS / RECAP
def brics_counts(m):
    fm = BRICS.BreakBRICSBonds(m)
    c1 = Counter(); c2 = Counter()
    for f in Chem.GetMolFrags(fm, asMols=True):
        c1["BRICS:" + Chem.MolToSmiles(f)] += 1
        g = Chem.RWMol(f)
        for a in g.GetAtoms():
            if a.GetAtomicNum() == 0: a.SetIsotope(0)
        c2["BRICSg:" + Chem.MolToSmiles(g)] += 1
    return dict(c1), dict(c2)


# RECAP-flat: simultaneous cleavage at every RECAP bond type (Hussain & Rea 2010; bond definitions from rdkit.Chem.Recap.reactionDefs).
# RDKit's hierarchical RecapDecompose is exponential in the number of cleavable bonds: on this corpus it timed out (4 s) for 726 and
# crashed ('pSmi') for 118 of 21,485 lipids, all large polyamines -> RECAP leaves would be missing in a size-correlated way.
# Leaves of the hierarchy = fragments with no cleavable bond left = all-bonds-cut fragments (up to rare bond-eligibility interactions).
_RECAP_BONDS = [  # (SMARTS with the two atoms of the cut bond mapped :1 :2 ; bond is cut between them)
    "[#7;+0;D2,D3:1]!@[C:2](!@=O)!@[#7;+0;D2,D3]",                     # urea (both N-C cut via symmetric match)
    "[C;!$(C([#7])[#7]):1](=!@O)!@[#7;+0;!D1:2]",                      # amide C-N
    "[C:1](=!@O)!@[O;+0:2]",                                           # ester C-O
    "[N;!D1;+0;!$(N-C=[#7,#8,#15,#16]):1]-!@[*:2]",                    # amine N-X (all non-ring bonds at a non-amide N)
    "[#7;R;D3;+0:1]-!@[*:2]",                                          # cyclic amine N-exocyclic
    "[#6:1]-!@[O;+0;D2:2]-!@[#6]",                                     # ether/ester O: first C-O bond
    "[#6]-!@[O;+0;D2:1]-!@[#6:2]",                                     # ether/ester O: second O-C bond
    "[C:1]=!@[C:2]",                                                   # olefin
    "[n;+0:1]-!@[C:2]",                                                # aromatic N - aliphatic C
    "[O]=[C]-@[N;+0:1]-!@[C:2]",                                       # lactam N - aliphatic C
    "[c:1]-!@[c:2]",                                                   # biaryl
    "[#7;+0;D2,D3:1]-!@[S:2](=O)=O",                                   # sulfonamide
]
_RECAP_P = [Chem.MolFromSmarts(x) for x in _RECAP_BONDS]
for _x, _p in zip(_RECAP_BONDS, _RECAP_P): assert _p is not None, _x


def recap_counts(m, tmax=None):
    cut = set()
    for p in _RECAP_P:
        for mt in m.GetSubstructMatches(p):
            ids = [a for a in mt]
            # the mapped pair is the first and second MAPPED atoms; recover by map numbers
            mp = {at.GetAtomMapNum(): mt[k] for k, at in enumerate(p.GetAtoms()) if at.GetAtomMapNum()}
            if 1 in mp and 2 in mp:
                b = m.GetBondBetweenAtoms(mp[1], mp[2])
                if b is not None: cut.add(b.GetIdx())
    if not cut: return {"RECAP:" + Chem.MolToSmiles(m): 1}, False
    fm = Chem.FragmentOnBonds(m, sorted(cut), addDummies=True, dummyLabels=[(0, 0)] * len(cut))
    out = Counter()
    for idxs in Chem.GetMolFrags(fm, asMols=False):
        if sum(1 for i in idxs if fm.GetAtomWithIdx(i).GetAtomicNum() > 0) < 2: continue
        out["RECAP:" + Chem.MolFragmentToSmiles(fm, atomsToUse=list(idxs), canonical=True)] += 1
    return dict(out), False


# ---------------------------------------------------------------- tail motifs / cores
BASIC_N = P("[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O]);!$(N#*);!$(N=*);!$([N]-C=C-C=O)]")
ESTER = P("[CX3:1](=[OX1])[OX2:2][#6:3]")
AMIDE = P("[CX3:1](=[OX1])[NX3:2]")


def domains(m):
    ri = m.GetRingInfo()
    keep = set(a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and not ri.NumAtomRings(a.GetIdx()))
    seen = set(); out = []
    for s in sorted(keep):
        if s in seen: continue
        comp = []; st = [s]; seen.add(s)
        while st:
            u = st.pop(); comp.append(u)
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in keep and v not in seen: seen.add(v); st.append(v)
        cs = set(comp)
        ends = [u for u in comp if m.GetAtomWithIdx(u).GetDegree() == 1]
        if len(comp) >= 6 and ends:
            adj = {u: [nb.GetIdx() for nb in m.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() in cs] for u in comp}
            out.append((comp, adj, ends))
    return out


def _bfs(adj, srcs):
    d = {s: 0 for s in srcs}; q = list(srcs)
    for u in q:
        for v in adj[u]:
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d


def _is_carbonyl(a):
    return a.GetSymbol() == "C" and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(a).GetSymbol() in ("O", "S") for b in a.GetBonds())


def _attach_types(m, a, cs):
    at = m.GetAtomWithIdx(a); types = set()
    out_nb = [nb for nb in at.GetNeighbors() if nb.GetIdx() not in cs]
    if _is_carbonyl(at):
        het = sorted(nb.GetSymbol() for nb in out_nb if not (m.GetBondBetweenAtoms(a, nb.GetIdx()).GetBondTypeAsDouble() == 2))
        if het == ["O"]:
            o = [nb for nb in out_nb if nb.GetSymbol() == "O" and m.GetBondBetweenAtoms(a, nb.GetIdx()).GetBondTypeAsDouble() == 1][0]
            types.add("acyl_acid" if o.GetDegree() == 1 else "acyl_ester")
        elif het == ["N"]: types.add("acyl_amide")
        elif het == ["N", "O"]: types.add("acyl_carbamate")
        elif het == ["N", "N"]: types.add("acyl_urea")
        elif het == ["O", "O"]: types.add("acyl_carbonate")
        elif het == ["S"]: types.add("acyl_thioester")
        elif not het: types.add("acyl_ketone_or_other")
        else: types.add("acyl_other")
        return types
    for nb in out_nb:
        s = nb.GetSymbol()
        if nb.IsInRing() and s == "C":
            types.add("aryl" if nb.GetIsAromatic() else "cycloalkyl")
        elif s == "O":
            if nb.GetDegree() == 1: types.add("hydroxyl")
            else:
                oth = [x for x in nb.GetNeighbors() if x.GetIdx() != a]
                if any(_is_carbonyl(x) for x in oth): types.add("alkoxy_ester_or_carbonate")
                elif any(x.GetIsAromatic() for x in oth): types.add("aryl_ether")
                elif any(x.GetSymbol() in ("N", "S", "P") for x in oth): types.add("O-hetero")
                else: types.add("ether")
        elif s == "N":
            if nb.GetIsAromatic(): types.add("azole_N")
            elif nb.GetFormalCharge() > 0: types.add("quat_N")
            elif any(_is_carbonyl(x) for x in nb.GetNeighbors() if x.GetIdx() != a): types.add("amide_or_carbamate_N")
            else: types.add("amine_N")
        elif s == "S":
            types.add("disulfide" if any(x.GetSymbol() == "S" for x in nb.GetNeighbors() if x.GetIdx() != a) else "thioether")
        elif s in ("F", "Cl", "Br", "I"): types.add("halo")
        else: types.add("other_" + s)
    return types or {"none"}


def tail_motifs(m):
    """returns Counter of TM:* features (counts) and names dict."""
    out = Counter(); names = {}
    doms = domains(m)
    nd = len(doms)
    out[f"TM:n_domains_eq_{min(nd, 6)}"] = 1
    if nd == 0:
        out["TM:no_tail_domain"] = 1
    Ld_list = []
    for comp, adj, ends in doms:
        cs = set(comp)
        anchors = [u for u in comp if any(nb.GetIdx() not in cs for nb in m.GetAtomWithIdx(u).GetNeighbors())]
        if not anchors: anchors = [comp[0]]
        dA = _bfs(adj, anchors); dE = _bfs(adj, ends)
        Ld = max(dA[e] + 1 for e in ends); Ld_list.append(Ld)
        out[f"TM:tail_has_length_{min(max(Ld, 5), 24)}"] += 1
        # arms (methyl end paths to nearest anchor): per-end lengths
        endL = sorted(dA[e] + 1 for e in ends)
        if len(ends) >= 2: out["TM:tail_has_multiple_methyl_ends"] += 1
        # root anchors = anchors nearest to some end
        roots = set(); types_all = set()
        for e in ends:
            # walk to nearest anchor
            cur = e
            while cur not in anchors:
                cur = min(adj[cur], key=lambda x: dA[x])
            roots.add(cur)
        rt = Counter()
        for r in roots:
            for t in _attach_types(m, r, cs): rt[t] += 1
        for t in rt: out[f"TM:tail_root_{t}"] += 1
        # domain with several anchors: composition of anchor types
        at_types = set()
        for a_ in anchors: at_types |= _attach_types(m, a_, cs)
        out["TM:tail_anchor_set_" + "+".join(sorted(at_types))] += 1
        # branch points
        for b in comp:
            if len(adj[b]) < 3: continue
            d = dA[b]
            sizes = []
            for nb in adj[b]:
                # component of nb after removing b
                seen = {b, nb}; st = [nb]; cnt = 0; has_anchor = False
                while st:
                    u = st.pop(); cnt += 1
                    if u in anchors: has_anchor = True
                    for v in adj[u]:
                        if v not in seen: seen.add(v); st.append(v)
                if not has_anchor: sizes.append(cnt)
            sizes = sorted(sizes)
            if len(sizes) >= 2:
                s1, s2 = sizes[0], sizes[1]
                dk = min(d, 4); sk = min(s1, 4)
                out[f"TM:branch_dist{dk}{'+' if dk == 4 else ''}_smallest_arm{sk}{'+' if sk == 4 else ''}"] += 1
                if s1 == 1 and s2 == 1 and len(sizes) == 2: out["TM:branch_terminal_isopropyl_(CH3)2CH"] += 1
                if s1 == 1 and s2 == 2 and len(sizes) == 2: out["TM:branch_anteiso_(CH3)(Et)CH"] += 1
                if len(sizes) >= 3 and sizes[:3] == [1, 1, 1]: out["TM:branch_tert-butyl_terminal"] += 1
                if s1 >= 4: out[f"TM:branch_long_both_arms_dist{min(d, 3)}{'+' if d >= 3 else ''}"] += 1
        # anchor bifurcation (sec-alkyl: anchor carbon with two chain arms >= 4)
        for a_ in anchors:
            ch = adj[a_]
            if len(ch) >= 2:
                big = 0
                for nb in ch:
                    seen = {a_, nb}; st = [nb]; cnt = 0
                    while st:
                        u = st.pop(); cnt += 1
                        for v in adj[u]:
                            if v not in seen: seen.add(v); st.append(v)
                    if cnt >= 4: big += 1
                if big >= 2: out["TM:anchor_bifurcated_sec-alkyl_(two arms>=4C)"] += 1
        # double bonds
        ndb = 0; delta_list = []; omega_list = []
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in cs and j in cs and b.GetBondTypeAsDouble() == 2:
                ndb += 1
                dl = min(dA[i], dA[j]) + 1; om = min(dE[i], dE[j]) + 1
                delta_list.append(dl); omega_list.append(om)
                out[f"TM:db_delta_{min(dl, 17)}{'+' if dl >= 17 else ''}"] += 1
                out[f"TM:db_omega_{min(om, 13)}{'+' if om >= 13 else ''}"] += 1
                for x in (i, j):
                    for nb in m.GetAtomWithIdx(x).GetNeighbors():
                        if nb.GetIdx() not in (i, j) and _is_carbonyl(nb): out["TM:db_conjugated_to_carbonyl"] += 1
                if min(dE[i], dE[j]) == 0: out["TM:db_terminal_vinyl_(=CH2)"] += 1
        if ndb:
            out["TM:tail_unsaturated_(any_C=C_in_a_tail)"] += 1
            out[f"TM:tail_with_{min(ndb, 3)}{'+' if ndb >= 3 else ''}_C=C"] += 1
        else:
            out["TM:tail_saturated"] += 1
        if ndb >= 2:
            dl_sorted = sorted(delta_list)
            gaps = [dl_sorted[k + 1] - dl_sorted[k] for k in range(len(dl_sorted) - 1)]
            if 3 in gaps: out["TM:db_skipped_(methylene_interrupted)_diene"] += 1
            if 2 in gaps: out["TM:db_conjugated_diene"] += 1
            if any(g >= 4 for g in gaps): out["TM:db_distant_multi_unsat"] += 1
    if Ld_list:
        out[f"TM:Lmax_eq_{min(max(max(Ld_list), 5), 24)}"] = 1
        out[f"TM:Lmin_eq_{min(max(min(Ld_list), 5), 24)}"] = 1
        for k in (8, 10, 12, 14, 16, 18):
            if min(Ld_list) >= k: out[f"TM:Lmin_ge_{k}"] = 1
            if max(Ld_list) >= k: out[f"TM:Lmax_ge_{k}"] = 1
        d_ = max(Ld_list) - min(Ld_list)
        out[f"TM:L_spread_{min(d_, 6)}{'+' if d_ >= 6 else ''}"] = 1
        if nd >= 2:
            out["TM:all_domains_same_length" if d_ == 0 else "TM:domains_differ_in_length"] = 1
            nu = sum(1 for _ in [0])  # placeholder (kept simple)
    # N -> ester / amide geometry
    bn = [x[0] for x in m.GetSubstructMatches(BASIC_N)]
    if bn:
        dm = Chem.GetDistanceMatrix(m)
        for lab, pat in (("ester", ESTER), ("amide", AMIDE)):
            best_acyl = None; best_alk = None
            for mt in m.GetSubstructMatches(pat):
                cC, het = mt[0], mt[2]
                da = min(dm[n][cC] for n in bn); db = min(dm[n][het] for n in bn)
                if da < db: best_acyl = da if best_acyl is None else min(best_acyl, da)       # N on the acyl (carbonyl-C) side
                else: best_alk = db if best_alk is None else min(best_alk, db)                 # N on the O/N (alkoxy/amino) side
            if best_acyl is not None: out[f"TM:N_{lab}_Nside_acyl_dist{int(min(best_acyl, 9))}{'+' if best_acyl >= 9 else ''}_to_carbonylC"] = 1
            if best_alk is not None: out[f"TM:N_{lab}_Nside_alkoxy_dist{int(min(best_alk, 9))}{'+' if best_alk >= 9 else ''}_to_{'O' if lab == 'ester' else 'N'}"] = 1
    return out


def cores(m):
    doms = domains(m)
    if not doms: return {}
    dom_atoms = {}
    for k, (comp, adj, ends) in enumerate(doms):
        for u in comp: dom_atoms[u] = k
    bonds = [b.GetIdx() for b in m.GetBonds() if (b.GetBeginAtomIdx() in dom_atoms) != (b.GetEndAtomIdx() in dom_atoms)]
    if not bonds: return {}
    fm = Chem.FragmentOnBonds(m, bonds, addDummies=True, dummyLabels=[(0, 0)] * len(bonds))
    out = Counter()
    for idxs in Chem.GetMolFrags(fm, asMols=False):
        sub = Chem.MolFragmentToSmiles(fm, atomsToUse=list(idxs), canonical=True)
        if sum(1 for i in idxs if fm.GetAtomWithIdx(i).GetAtomicNum() > 0) < 3: continue   # drop lone OH / NH2 / methyl scraps
        is_tail = any(i in dom_atoms for i in idxs if i < m.GetNumAtoms())
        out[("TAIL:" if is_tail else "HEAD:") + sub] += 1
    return dict(out)


# ---------------------------------------------------------------- driver for one molecule
def one(smi):
    m = Chem.MolFromSmiles(smi)
    res = {"smi": smi}
    if m is None: res["fail"] = "parse"; return res
    feats = Counter(); names = {}
    mc, nm = morgan_counts(m)
    feats.update(mc); names.update({k: v for k, v in nm.items() if v})
    b1, b2 = brics_counts(m); feats.update(b1); feats.update(b2)
    rc, to = recap_counts(m); feats.update(rc); res["recap_timeout"] = to
    feats.update(fg_counts(m))
    feats.update(tail_motifs(m))
    feats.update(cores(m))
    res["feats"] = dict(feats); res["names"] = names
    return res
