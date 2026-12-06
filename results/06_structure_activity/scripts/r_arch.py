"""Stream R: OWN tail-architecture parser (does not read stored IL_tail* columns, does not call p3feat.chains).
parse(smiles) -> (lipid_summary dict, list of per-domain dicts).

Definitions (all graph computations on IL_SMILES; RDKit 2025.9.6):
  HYDROPHOBIC DOMAIN = connected set of ACYCLIC CARBON atoms (joined by C-C bonds of any order; ring atoms and
      heteroatoms excluded). Acyl carbonyl carbons are members (they are carbon atoms).
  LEAF = domain carbon with exactly one in-domain neighbour (or none, 1-C domain) and no heavy neighbour outside the
      domain except F (CF3 end). Leaf types: CH3 / =CH2 / terminal alkyne CH.
  TAIL DOMAIN ("tail", chemist's chain) = domain with >=1 leaf and >=6 C. Short leaf-bearing domains (<6 C: N-methyl,
      ethyl, butyl...) are 'short_alkyl'. Leaf-less domains are SPACERS.
  ARM: the domain is a tree rooted at ROOT = the domain's attach atom nearest (topological bonds) to the head cation/amine
      (basic N, quaternary N+, aromatic n+; fall back to any N, else any attach atom). Heavy-path decomposition: from the
      root follow the child with the greatest subtree height (ties: lower atom index) to a leaf = MAIN path; every other
      child subtree starts a SIDE path. A path with >=6 carbons is an ARM; shorter side paths are short branches
      (size = carbons, position = depth of the branch node). n_arms = number of paths with >=6 C.
      Main-path length includes the stem (root .. first branch point).
  ATTACH TYPE (primary linkage): decided at the root, see _attach(). Distance d_N_link = bonds from nearest head N to
      the LINKAGE ATOM (ester carbonyl C for acyl and alkoxy esters, amide C, ether O, N for N-alkyl, S for thioether).
  BRANCH POSITION p = depth of the first branch node counting the root as 1; for acyl-type roots (root carries =O)
      p = depth-1 so alpha-carbon = 1. p=1 adjacent to linkage; p=2 'beta' (Guerbet 2-alkyl alkoxy, 3-alkyl acyl).
  C=C: counted inside domain atoms; position delta = depth of the nearer carbon from the root (C1 = root; acyl C1 =
      carbonyl, so oleoyl = delta9); omega = main-path length minus delta (oleoyl omega9). Geometry from SMILES stereo.
"""
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

P = Chem.MolFromSmarts
BASIC_N = P("[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O]);!$(N#*);!$(N=*);!$([N]-C=C-C=O)]")
QUAT_N = P("[N+,n+;!$([N+]-[O-]);!$([N+]=O);!$([N+]=*)]")
STEROL = P("C1CCC2C(C1)CCC1C2CCC2CCCC12")


def _domains(m):
    ri = m.GetRingInfo()
    inC = {a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and not ri.NumAtomRings(a.GetIdx()) and not a.GetIsAromatic()}
    seen, comps = set(), []
    for s in sorted(inC):
        if s in seen:
            continue
        st, comp = [s], []
        seen.add(s)
        while st:
            u = st.pop(); comp.append(u)
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in inC and v not in seen:
                    seen.add(v); st.append(v)
        comps.append(sorted(comp))
    return inC, comps


def _carbonyl_O(m, a):
    """atom a has a double-bonded O neighbour?"""
    for b in a.GetBonds():
        o = b.GetOtherAtom(a)
        if o.GetSymbol() == "O" and b.GetBondTypeAsDouble() == 2:
            return True
    return False


def _acyl_carbons(m):
    return {a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and not a.GetIsAromatic() and _carbonyl_O(m, a)}


def _attach(m, root, dom, acyl):
    """Return (type, linkage_atom_idx, other_info) for the domain root atom."""
    a = m.GetAtomWithIdx(root)
    nbs = [n for n in a.GetNeighbors() if n.GetIdx() not in dom]
    # drop carbonyl =O when root is an acyl carbon
    heavy = []
    for n in nbs:
        bt = m.GetBondBetweenAtoms(root, n.GetIdx()).GetBondTypeAsDouble()
        if n.GetSymbol() == "O" and bt == 2:
            continue
        heavy.append(n)
    if not heavy:
        return "none", root
    prio = {"O": 0, "N": 1, "S": 2}
    heavy.sort(key=lambda n: (prio.get(n.GetSymbol(), 3), n.GetIdx()))
    x = heavy[0]
    sx = x.GetSymbol()
    is_acyl = root in acyl
    if x.IsInRing() and sx == "C":
        return "ring_C", x.GetIdx()
    if sx == "O":
        others = [o for o in x.GetNeighbors() if o.GetIdx() != root]
        if not others:
            return "hydroxyl_acyl" if is_acyl else "hydroxyl", x.GetIdx()
        o = others[0]
        if is_acyl:
            if o.GetIdx() in acyl:
                return "anhydride", root
            return "ester_acyl", root
        if o.GetIdx() in acyl:
            # alkoxy side of an acyl-O: ester / carbonate / carbamate
            sub = [z for z in o.GetNeighbors() if z.GetIdx() != x.GetIdx()]
            els = sorted(z.GetSymbol() for z in sub if not (z.GetSymbol() == "O" and m.GetBondBetweenAtoms(o.GetIdx(), z.GetIdx()).GetBondTypeAsDouble() == 2))
            if "O" in els:
                return "carbonate_alkoxy", o.GetIdx()
            if "N" in els:
                return "carbamate_alkoxy", o.GetIdx()
            return "ester_alkoxy", o.GetIdx()
        if o.GetSymbol() in ("P", "S"):
            return "phos_sulf_ester", x.GetIdx()
        return "ether", x.GetIdx()
    if sx == "N":
        nacyl = any(z.GetIdx() in acyl for z in x.GetNeighbors() if z.GetIdx() != root)
        if is_acyl:
            return "amide_acyl", root
        if nacyl:
            return "amide_N_alkyl", x.GetIdx()
        if x.GetIsAromatic():
            return "N_alkyl_azole", x.GetIdx()
        if x.GetFormalCharge() > 0:
            return "N_alkyl_quat", x.GetIdx()
        return "N_alkyl_amine", x.GetIdx()
    if sx == "S":
        others = [o for o in x.GetNeighbors() if o.GetIdx() != root]
        if any(o.GetSymbol() == "S" for o in others):
            return "disulfide", x.GetIdx()
        if is_acyl:
            return "thioester_acyl", root
        if any(m.GetBondBetweenAtoms(x.GetIdx(), o.GetIdx()).GetBondTypeAsDouble() == 2 for o in others) or x.GetDegree() > 2:
            return "sulfur_other", x.GetIdx()
        return "thioether", x.GetIdx()
    if x.GetIsAromatic():
        return "ring_C", x.GetIdx()
    return "other_" + sx, x.GetIdx()


def _has_sterol(m):
    ri = m.GetRingInfo(); rings = [set(r) for r in ri.BondRings()]
    n = len(rings); seen = set()
    for i in range(n):
        if i in seen: continue
        comp = [i]; seen.add(i); st = [i]
        while st:
            u = st.pop()
            for j in range(n):
                if j not in seen and rings[u] & rings[j]:
                    seen.add(j); st.append(j); comp.append(j)
        if sorted(len(rings[k]) for k in comp) == [5, 6, 6, 6]: return True
    return False


def parse(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, []
    n_heavy = m.GetNumHeavyAtoms()
    inC, comps = _domains(m)
    acyl = _acyl_carbons(m)
    dm = Chem.GetDistanceMatrix(m)
    basic = [x[0] for x in m.GetSubstructMatches(BASIC_N)]
    quat = [x[0] for x in m.GetSubstructMatches(QUAT_N)]
    heads = sorted(set(basic) | set(quat))
    if not heads:
        heads = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "N"]
    domset_of = {}
    for ci, c in enumerate(comps):
        for a in c:
            domset_of[a] = ci

    doms = []
    n_short = 0
    spacer_C = 0
    for ci, comp in enumerate(comps):
        cs = set(comp)
        leaves, attach = [], []
        for u in comp:
            at = m.GetAtomWithIdx(u)
            dn = [n.GetIdx() for n in at.GetNeighbors() if n.GetIdx() in cs]
            non = [n for n in at.GetNeighbors() if n.GetIdx() not in cs]
            non_nocarbonylO = [n for n in non if not (n.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, n.GetIdx()).GetBondTypeAsDouble() == 2)]
            if len(dn) <= 1 and all(n.GetSymbol() == "F" for n in non_nocarbonylO) and not (u in acyl):
                leaves.append(u)
            if any(n.GetSymbol() != "F" for n in non_nocarbonylO):
                attach.append(u)
        n = len(comp)
        if not leaves:
            spacer_C += n
            continue
        if n < 6:
            n_short += 1
            continue
        if not attach:
            continue  # pure hydrocarbon molecule
        # root = attach atom nearest to a head N
        if heads:
            root = min(attach, key=lambda u: (min(dm[u][h] for h in heads), u))
        else:
            root = attach[0]
        # tree
        parent = {root: None}; order = [root]; depth = {root: 1}
        for u in order:
            for nb in m.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in cs and v not in parent:
                    parent[v] = u; depth[v] = depth[u] + 1; order.append(v)
        children = {u: [] for u in order}
        for u in order[1:]:
            children[parent[u]].append(u)
        # prune acyl-carbon leaves (the C(=O) of an alpha-amino-acid/Ugi/branch carbonyl is polar head, not a methyl-like branch)
        pruned = set()
        for u in order[1:]:
            if u in acyl and not children[u]:
                pruned.add(u)
        for u in list(children):
            children[u] = [c for c in children[u] if c not in pruned]
        height = {}
        for u in reversed(order):
            height[u] = 1 + max((height[c] for c in children[u]), default=0)
        heavy_child = {u: (min(children[u], key=lambda c: (-height[c], c)) if children[u] else None) for u in order}
        paths = []  # dict(len, main, branch_depth, nodes)
        stack = [(root, True, None)]
        while stack:
            s, ismain, bdepth = stack.pop()
            u = s; nodes = []
            while u is not None:
                nodes.append(u)
                for c in children[u]:
                    if c != heavy_child[u]:
                        stack.append((c, False, depth[u]))
                u = heavy_child[u]
            paths.append(dict(len=len(nodes), main=ismain, bdepth=bdepth, nodes=nodes))
        arms = [p for p in paths if p["len"] >= 6]
        shorts = [p for p in paths if (not p["main"]) and p["len"] < 6]
        longs = [p for p in paths if (not p["main"]) and p["len"] >= 6]
        branch_nodes = sorted({p["bdepth"] for p in paths if not p["main"]})
        root_acyl = root in acyl
        atype, link = _attach(m, root, cs, acyl)
        first_branch = branch_nodes[0] if branch_nodes else None
        bpos = (first_branch - (1 if root_acyl else 0)) if first_branch is not None else None
        # C=C
        dbl = []
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in cs and j in cs and b.GetBondTypeAsDouble() == 2:
                dbl.append(b)
        trip = sum(1 for b in m.GetBonds() if b.GetBeginAtomIdx() in cs and b.GetEndAtomIdx() in cs and b.GetBondTypeAsDouble() == 3)
        main_nodes = [p for p in paths if p["main"]][0]["nodes"]
        main_len = len(main_nodes)
        deltas, omegas, geoms = [], [], []
        for b in dbl:
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            k = min(depth[i], depth[j])
            deltas.append(k - (0))
            omegas.append(main_len - k if (i in main_nodes and j in main_nodes) else np.nan)
            st = str(b.GetStereo())
            geoms.append("Z" if st in ("STEREOZ", "STEREOCIS") else "E" if st in ("STEREOE", "STEREOTRANS") else "u")
        dpos = sorted(deltas)
        conj = skip = 0
        for x in range(len(dbl)):
            for y in range(x + 1, len(dbl)):
                a1 = {dbl[x].GetBeginAtomIdx(), dbl[x].GetEndAtomIdx()}
                a2 = {dbl[y].GetBeginAtomIdx(), dbl[y].GetEndAtomIdx()}
                dmin = min(dm[p][q] for p in a1 for q in a2)
                if dmin == 1:
                    conj += 1
                elif dmin == 2:
                    skip += 1
        # hetero attachments on non-root attach atoms
        extra = {"OH": 0, "O_other": 0, "N": 0, "S": 0, "F": 0, "other": 0, "ring": 0}
        for u in attach:
            if u == root or u in pruned:
                continue
            at = m.GetAtomWithIdx(u)
            for nb in at.GetNeighbors():
                if nb.GetIdx() in cs:
                    continue
                if nb.GetSymbol() == "O" and m.GetBondBetweenAtoms(u, nb.GetIdx()).GetBondTypeAsDouble() == 2:
                    extra["O_other"] += 1  # ketone / carbonyl inside chain
                elif nb.GetSymbol() == "O":
                    extra["OH" if nb.GetTotalNumHs() == 1 and nb.GetDegree() == 1 else "O_other"] += 1
                elif nb.GetSymbol() in ("N", "S"):
                    extra[nb.GetSymbol()] += 1
                elif nb.IsInRing():
                    extra["ring"] += 1
                else:
                    extra["other"] += 1
        fcount = sum(1 for u in comp for nb in m.GetAtomWithIdx(u).GetNeighbors() if nb.GetSymbol() == "F")
        dN = float(min(dm[link][h] for h in heads)) if heads else np.nan
        # amine to the nearest ester-type carbonyl on the path (ester linkages only)
        n_acylC = sum(1 for u in comp if u in acyl)
        leaf_types = []
        for u in leaves:
            at = m.GetAtomWithIdx(u)
            bo = [m.GetBondBetweenAtoms(u, nb.GetIdx()).GetBondTypeAsDouble() for nb in at.GetNeighbors() if nb.GetIdx() in cs]
            leaf_types.append("CH3" if bo and bo[0] == 1 else "=CH2" if bo and bo[0] == 2 else "#CH" if bo and bo[0] == 3 else "?")
        doms.append(dict(
            n_C=n, n_C_noCO=n - n_acylC, main_len=main_len, n_arms=len(arms), arm_lens=sorted([p["len"] for p in arms], reverse=True),
            n_long_branch=len(longs), n_short_branch=len(shorts), short_sizes=sorted(p["len"] for p in shorts),
            branch_pos=bpos, n_branch_nodes=len(branch_nodes), root_acyl=int(root_acyl), attach=atype, d_N_link=dN,
            n_dbl=len(dbl), n_trip=trip, dpos=dpos, omegas=omegas, geoms=geoms, conj=conj, skip=skip, extra=extra, F=fcount,
            leaf_types=leaf_types, n_attach=len(attach)))
    # lipid-level summary
    s = {}
    s["n_heavy"] = n_heavy
    s["n_head_N"] = len(heads)
    s["n_dom"] = len(doms)
    s["n_dom6"] = sum(1 for d in doms if d["n_arms"] >= 1)          # domains with a real >=6 C chain (excludes compact tert-octyl / isoprenyl-like blobs)
    s["n_dom_compact"] = sum(1 for d in doms if d["n_arms"] == 0)
    s["tail_C_arm"] = int(sum(d["n_C"] for d in doms if d["n_arms"] >= 1))
    s["head_fallback"] = int(not (basic or quat))
    s["n_arms"] = int(sum(d["n_arms"] for d in doms))
    s["n_short_alkyl"] = n_short
    s["spacer_C"] = spacer_C
    tc = [d["n_C"] for d in doms]
    s["tail_C"] = int(sum(tc))
    s["tail_C_noCO"] = int(sum(d["n_C_noCO"] for d in doms))
    s["dom_len_max"] = max(tc) if tc else 0
    s["dom_len_min"] = min(tc) if tc else 0
    s["dom_len_mean"] = float(np.mean(tc)) if tc else 0.0
    s["dom_asym"] = (max(tc) - min(tc)) if len(tc) > 1 else 0
    s["dom_asym_rel"] = ((max(tc) - min(tc)) / (max(tc) + min(tc))) if len(tc) > 1 else 0.0
    al = sorted([L for d in doms for L in d["arm_lens"]], reverse=True)
    s["arm_len_max"] = al[0] if al else 0
    s["arm_len_min"] = al[-1] if al else 0
    s["arm_len_mean"] = float(np.mean(al)) if al else 0.0
    s["arm_asym"] = (al[0] - al[-1]) if len(al) > 1 else 0
    s["C_per_arm"] = (s["tail_C"] / s["n_arms"]) if s["n_arms"] else np.nan
    s["main_len_mean"] = float(np.mean([d["main_len"] for d in doms])) if doms else np.nan
    s["head_heavy"] = n_heavy - s["tail_C"]
    s["tailC_per_head_atom"] = (s["tail_C"] / s["head_heavy"]) if s["head_heavy"] > 0 else np.nan
    s["tailC_per_headN"] = (s["tail_C"] / len(heads)) if heads else np.nan
    # attachment type counts
    types = ["phos_sulf_ester", "ester_acyl", "ester_alkoxy", "amide_acyl", "amide_N_alkyl", "N_alkyl_amine", "N_alkyl_quat", "N_alkyl_azole", "ether",
             "thioether", "disulfide", "carbonate_alkoxy", "carbamate_alkoxy", "ring_C", "hydroxyl", "thioester_acyl", "anhydride",
             "sulfur_other", "hydroxyl_acyl", "none"]
    for t in types:
        s["att_" + t] = sum(1 for d in doms if d["attach"] == t)
    s["att_other"] = sum(1 for d in doms if d["attach"] not in types)
    s["n_ester_link"] = s["att_ester_acyl"] + s["att_ester_alkoxy"]
    # linkage class of the lipid (mode over tail domains)
    if doms:
        cnt = {}
        for d in doms:
            cnt[d["attach"]] = cnt.get(d["attach"], 0) + 1
        top = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        s["link_mode"] = top[0][0] if len(top) == 1 else "mixed"
        s["link_main"] = top[0][0]
    else:
        s["link_mode"] = "notail"; s["link_main"] = "notail"
    dN = [d["d_N_link"] for d in doms if np.isfinite(d["d_N_link"])]
    s["dN_link_min"] = float(min(dN)) if dN else np.nan
    s["dN_link_mean"] = float(np.mean(dN)) if dN else np.nan
    s["dN_link_max"] = float(max(dN)) if dN else np.nan
    de = [d["d_N_link"] for d in doms if d["attach"] in ("ester_acyl", "ester_alkoxy")]
    s["dN_ester_min"] = float(min(de)) if de else np.nan
    s["dN_ester_mean"] = float(np.mean(de)) if de else np.nan
    # branching
    bp = [d["branch_pos"] for d in doms if d["branch_pos"] is not None]
    s["n_branched_dom"] = len(bp)
    s["any_branched"] = int(len(bp) > 0) if doms else np.nan
    s["n_branch_alpha"] = sum(1 for b in bp if b == 1)
    s["n_branch_beta"] = sum(1 for b in bp if b == 2)
    s["n_branch_remote"] = sum(1 for b in bp if b >= 3)
    s["n_long_branch"] = int(sum(d["n_long_branch"] for d in doms))     # side paths >=6 C (Guerbet / sec-alkyl arms)
    s["n_methyl_branch"] = int(sum(sum(1 for z in d["short_sizes"] if z == 1) for d in doms))
    s["n_mid_branch"] = int(sum(sum(1 for z in d["short_sizes"] if 2 <= z <= 5) for d in doms))
    s["branch_min_pos"] = float(min(bp)) if bp else np.nan
    # unsaturation
    s["n_dbl"] = int(sum(d["n_dbl"] for d in doms))
    s["n_trip"] = int(sum(d["n_trip"] for d in doms))
    s["n_dom_unsat"] = sum(1 for d in doms if d["n_dbl"] > 0)
    s["n_dbl_conj"] = int(sum(d["conj"] for d in doms))
    s["n_dbl_skip"] = int(sum(d["skip"] for d in doms))
    allg = [g for d in doms for g in d["geoms"]]
    s["dbl_Z"] = allg.count("Z"); s["dbl_E"] = allg.count("E"); s["dbl_unspec"] = allg.count("u")
    allp = [p for d in doms for p in d["dpos"]]
    s["dbl_delta_min"] = float(min(allp)) if allp else np.nan
    allo = [o for d in doms for o in d["omegas"] if np.isfinite(o)]
    s["dbl_omega_min"] = float(min(allo)) if allo else np.nan
    s["dbl_max_per_dom"] = max([d["n_dbl"] for d in doms], default=0)
    # hetero / ring
    s["n_ring_tail"] = s["att_ring_C"]
    s["n_arm_OH"] = int(sum(d["extra"]["OH"] for d in doms))
    s["n_arm_Oother"] = int(sum(d["extra"]["O_other"] for d in doms))
    s["n_arm_N"] = int(sum(d["extra"]["N"] for d in doms))
    s["n_arm_S"] = int(sum(d["extra"]["S"] for d in doms))
    s["n_arm_hetero"] = int(sum(sum(d["extra"].values()) for d in doms))
    s["F_in_tail"] = int(sum(d["F"] for d in doms))
    s["has_F"] = int(any(a.GetSymbol() == "F" for a in m.GetAtoms()))
    s["has_Si"] = int(any(a.GetSymbol() == "Si" for a in m.GetAtoms()))
    s["has_S"] = int(any(a.GetSymbol() == "S" for a in m.GetAtoms()))
    s["has_sterol"] = int(_has_sterol(m))
    s["n_leaf_alkyne"] = int(sum(d["leaf_types"].count("#CH") for d in doms))
    s["n_leaf_vinyl"] = int(sum(d["leaf_types"].count("=CH2") for d in doms))
    s["has_tail"] = int(len(doms) > 0)
    return s, doms


ARCH_NUMERIC = None
