"""Stream H: transparent additive (Taft/Hammett-like) amine pKa-shift estimator + polyamine ensemble.

NOT a measurement and NOT apparent pKa. Aqueous, intrinsic (molecular) pKa of each basic nitrogen,
predicted as  pKa_site = ridge( class intercept + shell-wise counts of substituent types at topological
distance 2..5 from the N + ring-membership flags ), fitted on MEASURED basic-site pKa of aliphatic amines
(Baltruschat & Czodrowski 2020 compilation, redistributed in inputs/pka_training; read-only).
Polyamines: independent-site pKas + pairwise electrostatic penalties W(d) (literature priors, NOT fitted,
see W_BY_DIST) -> exact Boltzmann enumeration -> mean charge Z(pH) and pH50.
"""
import os, sys, itertools, numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

BALT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inputs", "pka_training") + os.sep

# ---- site finding -------------------------------------------------------------------------------
P = Chem.MolFromSmarts
# sp3 amine (same exclusions as p3feat.BASIC_N: not amide/sulfonamide/aniline/N-N/N-O/enamine-one)
AMINE = P("[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O]);!$(N#*);!$(N=*);!$([N]-C=C-C=O)]")
IMIDAZOLE_N = P("[nX2;r5]1:c:[nX3]:c:c1")      # N3 of an N-substituted imidazole (basic, pKa ~6.5-7)
PYRIDINE_N = P("[nX2;r6]")
AMIDINE = P("[NX3;!$(N-C=O)]-[CX3]=[NX2;!$(N-C=O)]")
GUAN = P("[NX3]C(=[NX2])[NX3]")
QUAT = P("[N+;X4;!$(N-[O-]);H0]")
IMIDAZOLIUM = P("[n+;X3]")


def neutral(m):
    """neutralise protonated amines so shell counts see heavy atoms only."""
    m2 = Chem.RWMol(m)
    for a in m2.GetAtoms():
        if a.GetSymbol() == "N" and a.GetFormalCharge() == 1 and a.GetTotalNumHs() > 0 and not a.GetIsAromatic():
            a.SetFormalCharge(0); a.SetNumExplicitHs(0); a.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(m2)
    except Exception:
        return m
    return m2.GetMol()


CATS = ["CO_ester", "CO_amide", "CO_other", "O_ether", "O_acyl", "N_amine", "N_amide", "N_arom", "N_other", "S", "Hal",
        "C_arom", "C_unsat"]


def atom_cat(m, a):
    """category of a (non-site) atom for shell counting; None = plain sp3 C / H-like (ignored)."""
    s = a.GetSymbol()
    if s == "C":
        if a.GetIsAromatic():
            return "C_arom"
        for b in a.GetBonds():
            o = b.GetOtherAtom(a)
            if b.GetBondTypeAsDouble() == 2 and o.GetSymbol() == "O":
                nb = [x.GetSymbol() for x in a.GetNeighbors()]
                if "O" in [x.GetSymbol() for x in a.GetNeighbors() if x.GetIdx() != o.GetIdx()]:
                    return "CO_ester"
                if "N" in nb:
                    return "CO_amide"
                return "CO_other"
            if b.GetBondTypeAsDouble() >= 2:
                return "C_unsat"
        return None
    if s == "O":
        if a.GetDegree() == 1 and any(b.GetBondTypeAsDouble() == 2 for b in a.GetBonds()):
            return None  # carbonyl O counted via its C
        for o in a.GetNeighbors():
            if o.GetSymbol() == "C" and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(o).GetSymbol() == "O" for b in o.GetBonds()):
                return "O_acyl"
        return "O_ether"
    if s == "N":
        if a.GetIsAromatic():
            return "N_arom"
        for o in a.GetNeighbors():
            if o.GetSymbol() == "C" and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(o).GetSymbol() in "OS" for b in o.GetBonds()):
                return "N_amide"
        return "N_amine" if a.GetIdx() in getattr(m, "_basicset", set()) else "N_other"
    if s == "S":
        return "S"
    if s in ("F", "Cl", "Br", "I"):
        return "Hal"
    return None


DMAX = 5


def site_features(m, i, dm=None, basicset=None, cats=None):
    """feature dict for amine site i (neutral graph)."""
    if dm is None:
        dm = Chem.GetDistanceMatrix(m)
    m._basicset = basicset if basicset is not None else set()
    a = m.GetAtomWithIdx(i)
    nh = a.GetDegree()  # heavy-atom substituents (neutral)
    f = {f"cls{nh}": 1.0}
    f["n_methylN"] = float(sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "C" and x.GetDegree() == 1))
    f["alpha_branch"] = float(sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "C" and x.GetDegree() >= 3))
    ri = m.GetRingInfo()
    sizes = [len(r) for r in ri.AtomRings() if i in r]
    for s in (3, 4, 5, 6, 7):
        f[f"ring{s}"] = float(s in sizes)
    if cats is None:
        cats = [atom_cat(m, x) for x in m.GetAtoms()]
    for j in range(m.GetNumAtoms()):
        d = int(dm[i][j])
        if d < 2 or d > DMAX or j == i:
            continue
        c = cats[j]
        if c:
            f[f"{c}_d{d}"] = f.get(f"{c}_d{d}", 0.0) + 1.0
    # heteroatoms sharing a ring with the site at distance 3 (morpholine O, piperazine N', thiomorpholine S)
    rings = [set(r) for r in ri.AtomRings() if i in r]
    rh = 0
    for r in rings:
        for j in r:
            if j != i and m.GetAtomWithIdx(j).GetSymbol() in ("O", "N", "S") and int(dm[i][j]) == 3:
                rh += 1
    f["ring_het_d3"] = float(rh)
    # N-aryl on a different N not counted; 'aromatic C at d2' = benzylic/heteroaryl-methyl amine (C_arom_d2)
    return f


def basic_sites(m):
    """list of (atom_idx, kind): kind in amine / imidazole / pyridine / amidine / guanidine."""
    out = {}
    for t in m.GetSubstructMatches(AMINE):
        out[t[0]] = "amine"
    for t in m.GetSubstructMatches(IMIDAZOLE_N):
        out[t[0]] = "imidazole"
    for t in m.GetSubstructMatches(PYRIDINE_N):
        if t[0] not in out:
            out[t[0]] = "pyridine"
    for t in m.GetSubstructMatches(GUAN):
        for x in t:
            out.pop(x, None)
        out[t[0]] = "guanidine"
    for t in m.GetSubstructMatches(AMIDINE):
        out[t[0]] = "amidine"   # amidine N (the NX3 of N-C=N): strongly basic, fixed prior 11.5 (no training data)
    return out


# ---- additive model -------------------------------------------------------------------------------
class Additive:
    def __init__(self, lam=3.0):
        self.lam = lam; self.names = None; self.coef = None; self.intercept = 0.0; self.mu = None

    def fit(self, rows, y):
        names = sorted({k for r in rows for k in r})
        self.names = names
        X = np.array([[r.get(k, 0.0) for k in names] for r in rows])
        y = np.asarray(y, float)
        self.mu = X.mean(0); ym = y.mean()
        Xc = X - self.mu
        A = Xc.T @ Xc + self.lam * np.eye(X.shape[1])
        self.coef = np.linalg.solve(A, Xc.T @ (y - ym))
        self.intercept = ym
        return self

    def predict(self, rows):
        X = np.array([[r.get(k, 0.0) for k in self.names] for r in rows])
        return self.intercept + (X - self.mu) @ self.coef

    def table(self):
        import pandas as pd
        return pd.DataFrame(dict(feature=self.names, coef=self.coef, mean=self.mu)).sort_values("coef")


def load_measured(fn):
    """measured basic-site pKa: returns list of dict(mol, site, pka, aliphatic) for sp3-amine sites."""
    out = []
    for m in Chem.SDMolSupplier(BALT + fn):
        if m is None:
            continue
        pr = m.GetPropsAsDict()
        if pr.get("marvin_pKa_type") != "basic":
            continue
        i = int(pr["marvin_atom"])
        if m.GetAtomWithIdx(i).GetSymbol() != "N":
            continue
        mn = neutral(m)
        bs = basic_sites(mn)
        if bs.get(i) != "amine":
            continue
        # drop if the molecule carries a permanent charge elsewhere or the site is 3-valent aromatic-adjacent already excluded
        if any(a.GetFormalCharge() != 0 for a in mn.GetAtoms()):
            continue
        out.append(dict(mol=mn, site=i, pka=float(pr["pKa"]), id=pr.get("ID", Chem.MolToSmiles(mn)),
                        basicset={k for k, v in bs.items() if v == "amine"}))
    return out


# ---- polyamine ensemble ---------------------------------------------------------------------------
# pairwise penalty (pKa units) for protonating site j when site i is protonated, by topological bond distance.
# Literature priors from aqueous diamines after removing the statistical factor log10(4)=0.6:
# ethylenediamine (d=3) 9.9/6.9 -> W~2.5 ; 1,3-propanediamine (d=4) 10.6/8.9 -> ~1.1 ; putrescine (d=5) 10.8/9.4 -> ~0.8;
# cadaverine (d=6) ~0.5 ; HMDA (d=7) ~0.35.  Not fitted here; sensitivity: multiply by 0.5 / 1.5 (h03).
W_BY_DIST = {1: 3.0, 2: 3.0, 3: 2.5, 4: 1.1, 5: 0.8, 6: 0.5, 7: 0.35, 8: 0.25, 9: 0.2, 10: 0.15}


def penalty(d, scale=1.0):
    if d <= 0:
        return 0.0
    if d in W_BY_DIST:
        return scale * W_BY_DIST[d]
    return scale * (0.1 if d > 10 else 0.0)


def ensemble(pk, D, scale=1.0, phs=(4.5, 5.5, 6.5, 7.4)):
    """pk: intrinsic site pKas (list); D: pairwise topological distances (k x k). Exact enumeration (k<=12).
    Returns dict: Z at phs, pH50 (pH where mean # protonated = k/2), pK1 (pH where mean # protonated = 1... if k>=1,
    the first stepwise: pH at which mean protonated fraction crosses 0.5 of ONE site), pk_first (strongest site
    after penalties vanish = max intrinsic)."""
    k = len(pk)
    if k == 0:
        return dict(pH50=np.nan, **{f"Z{p}": 0.0 for p in phs})
    pk = np.asarray(pk, float)
    ln10 = np.log(10)
    W = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            W[a, b] = W[b, a] = penalty(int(D[a][b]), scale)
    states = np.array(list(itertools.product([0, 1], repeat=k)), float)           # 2^k x k
    pair = 0.5 * np.einsum("si,ij,sj->s", states, W, states)                       # sum_{i<j} s_i s_j W_ij
    base = states @ pk                                                              # sum s_i pK_i
    ns = states.sum(1)

    def mean_prot(ph):
        # ln weight = ln10 * ( sum s_i (pK_i - pH) - pair )
        lw = ln10 * (base - ns * ph - pair)
        lw -= lw.max(); w = np.exp(lw)
        return float((w * ns).sum() / w.sum())
    out = {f"Z{p}": mean_prot(p) for p in phs}
    # pH50: solve mean_prot(pH)=k/2 by bisection on [-2,16]
    lo, hi = -2.0, 16.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if mean_prot(mid) > k / 2:
            lo = mid
        else:
            hi = mid
    out["pH50"] = 0.5 * (lo + hi)
    return out
