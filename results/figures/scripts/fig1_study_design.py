"""Figure 1: study design and corpus overview.

Every number printed on the figure is computed here from the corpus files; the only literals are the
schematic z-values in panel a (schematic; stated in the caption).

Input: data/ (the released corpus).
Panel b needs umap-learn==0.5.12 (environment/requirements.txt) ONLY when its cached embedding is stale: the
embedding is stored in outputs/cache/fig1_umap_coords.csv and keyed by an md5 of the lipid list and the UMAP parameters.
Experiment year is the 4-digit year in the Experiment_ID tag (INITIALS_YEAR).
"""
import os, sys, re, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import paper_plot_style as S
from paper_plot_style import plt, CB
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, RegularPolygon
from matplotlib.ticker import FuncFormatter
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))                     # repository root
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))                      # this folder's outputs
TAG = "live data/"
ROOT = os.path.join(REPO, "data")
ILLUSTRATIVE_Z = (2.5, 0.0)          # panel a schematic only

rd = lambda p, **k: pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False, **k)
D = {w: rd(f"{ROOT}/data_{w}.csv") for w in ("vitro", "vivo")}
ALL = pd.concat([D[w].assign(arm=w) for w in D])
col = {"vitro": CB["blue"], "vivo": CB["orange"]}
assert (ALL.lab != "").all(), "blank lab label"
n_rows, n_exp, n_lab, n_pub = len(ALL), ALL.Experiment_ID.nunique(), ALL.lab.nunique(), ALL.Publication_PMID.nunique()
both = len(set(D["vitro"].Experiment_ID) & set(D["vivo"].Experiment_ID))
both_pmid = len(set(D["vitro"].Publication_PMID) & set(D["vivo"].Publication_PMID))

# corpus size (panel b). An LNP = one unique ionizable lipid + every other lipid component + all molar ratios
# (IL, HL, CHL, PEG, fifth component: structure and mol ratio). Blank = "not stated" and counts as a value of its own.
COMP = ["IL_SMILES", "IL_molratio", "HL_SMILES", "HL_molratio", "CHL_SMILES", "CHL_molratio",
        "PEG_SMILES", "PEG_molratio", "fifthcomponent_SMILES", "fifthcomponent_molratio"]
assert (ALL.IL_SMILES != "").all(), "row without an ionizable lipid"
lnp = {w: set(map(tuple, D[w][COMP].to_numpy())) for w in D}
lip = {w: set(D[w].IL_SMILES) for w in D}
SIZE = pd.DataFrame({"Total": [len(ALL), len(lnp["vitro"] | lnp["vivo"]), len(lip["vitro"] | lip["vivo"])],
                     "In vitro": [len(D["vitro"]), len(lnp["vitro"]), len(lip["vitro"])],
                     "In vivo": [len(D["vivo"]), len(lnp["vivo"]), len(lip["vivo"])]},
                    index=["Data points", "LNPs", "Ionizable lipids"])
SIZE.to_csv(os.path.join(FIG, "fig1_study_design_counts.csv"))
shared_lnp, shared_lip = len(lnp["vitro"] & lnp["vivo"]), len(lip["vitro"] & lip["vivo"])
# ---- panel b: UMAP of every unique ionizable lipid, coloured by the publication that supplies most of its rows
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as RG
RDLogger.DisableLog("rdApp.*")
# large neighbourhood + wide spread + weak repulsion: one connected manifold instead of many isolated islands
UMAP_PARAMS = dict(n_neighbors=250, min_dist=0.99, spread=4.0, repulsion_strength=0.2, negative_sample_rate=1,
                   metric="braycurtis", random_state=0)
FP = "morgan r=2, 2048 bits, counts"
_g = ALL.groupby(["IL_SMILES", "Publication_PMID"]).size().reset_index(name="n")
LIP = (_g.sort_values(["IL_SMILES", "n", "Publication_PMID"], ascending=[True, False, True])
         .drop_duplicates("IL_SMILES").reset_index(drop=True))
_key = hashlib.md5(("\n".join(LIP.IL_SMILES) + "\n" + "\n".join(LIP.Publication_PMID) + json.dumps(UMAP_PARAMS) + FP).encode()).hexdigest()
_csv, _keyf = os.path.join(FIG, "cache", "fig1_umap_coords.csv"), os.path.join(FIG, "cache", "fig1_umap_coords.key")
if os.path.exists(_csv) and os.path.exists(_keyf) and open(_keyf).read().strip() == _key:
    EMB = pd.read_csv(_csv, dtype={"IL_SMILES": str, "Publication_PMID": str})
    print("umap: cached embedding", len(EMB))
else:
    import umap
    gen = RG.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.zeros((len(LIP), 2048), dtype=np.float32)
    for i_, smi in enumerate(LIP.IL_SMILES):
        m_ = Chem.MolFromSmiles(smi)
        assert m_ is not None, f"unparseable ionizable lipid: {smi}"
        X[i_] = gen.GetCountFingerprintAsNumPy(m_)
    Y = umap.UMAP(**UMAP_PARAMS).fit_transform(X)
    EMB = LIP[["IL_SMILES", "Publication_PMID"]].assign(x=Y[:, 0], y=Y[:, 1])
    EMB.to_csv(_csv, index=False); open(_keyf, "w").write(_key + "\n")
    print("umap: computed", len(EMB))
assert len(EMB) == len(LIP) and (EMB.IL_SMILES.values == LIP.IL_SMILES.values).all()
# unique experiments per year (panel d): an experiment measured in both arms is ONE experiment (own category)
_arms = ALL.groupby("Experiment_ID").arm.agg(lambda a: "both" if a.nunique() > 1 else a.iloc[0])
EXP = _arms.rename("cat").reset_index().assign(yr=lambda d: d.Experiment_ID.str.extract(r"_(\d{4})")[0].astype(int))
assert EXP.yr.notna().all() and EXP.Experiment_ID.is_unique and (EXP.cat == "both").sum() == both
# ------------------------------------------------------------------ canvas: every axes placed in inches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, RegularPolygon
from matplotlib.ticker import FuncFormatter
import textwrap
C_TOP, C_H = 2.14, 1.22                                          # new panel c (SM-102 schematic): top and height, inches
SHIFT = C_TOP + C_H + 0.40 - 2.74                              # the lower rows move down by this much
W, H = S.W2, 6.08 + SHIFT
fig = plt.figure(figsize=(W, H))


def axin(x, ytop, w, h, **k):
    """Axes from top-left inch coordinates."""
    return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **k)


def letter(x, ytop, t, title=None):
    fig.text(x / W, 1 - ytop / H, t, fontsize=S.FS_PANEL, fontweight="bold", color=S.INK, ha="left", va="top")
    if title:
        fig.text((x + 0.17) / W, 1 - (ytop + 0.012) / H, title, fontsize=S.FS, color=S.INK, ha="left", va="top")


def text_w(txt, fs):
    """Rendered width of `txt` in inches (for tying a qualifier to its label)."""
    t = fig.text(0, 0, txt, fontsize=fs); bb = t.get_window_extent(renderer=fig.canvas.get_renderer()); t.remove()
    return bb.width / fig.dpi


thousands = FuncFormatter(lambda v, _: f"{int(v):,}")
SUB = dict(fontsize=S.FS, color=S.INK, ha="left", va="top")          # sub-heading in panel a
SUBNOTE = dict(fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")

# ================================================================== a: schematic (inch coordinates, y up)
AH = 1.95
A = axin(0, 0, W, AH); A.set_xlim(0, W); A.set_ylim(0, AH); A.axis("off")
letter(0.02, 0.0, "a")
LABC = [CB["blue"], CB["green"], CB["orange"]]
rng = np.random.default_rng(3)


def rbox(x, y, w, h, fc="white", ec=S.LIGHT, lw=S.LW_AXIS, r=0.04, z=1):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1):
    A.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=S.LW_RULE, color=S.MID,
               shrinkA=0, shrinkB=0, mutation_scale=4.5))


def zsample(n, kind="norm"):
    x = rng.normal(size=n) if kind == "norm" else rng.gamma(1.4, size=n)
    x = (x - x.mean()) / x.std()
    return -x if kind == "left" else x


def strip(xc, yc, scale, z, color, ms=1.7, jit=0.085):
    A.plot(xc + z * scale, yc + rng.uniform(-jit, jit, len(z)), "o", ms=ms, color=color, mew=0, alpha=0.9, zorder=3)


# --- a1: three published screens, each with a small icon
X1, CW, CHT = 0.24, 1.30, 0.38
CY = [1.40, 0.90, 0.40]
A.text(X1, AH - 0.02, "Published screens", **SUB)
A.text(X1, AH - 0.16, "each lab: own model, own library", **SUBNOTE)
cards = [("Laboratory A", "HeLa cells, library A"),
         ("Laboratory B", "DC2.4 cells, library B"),
         ("Laboratory C", "Mouse liver, library C")]
for (t1, t2), cy, c in zip(cards, CY, LABC):
    rbox(X1, cy - CHT / 2, CW, CHT, fc=S.tint(c, 0.88), ec=S.tint(c, 0.35))
    A.text(X1 + 0.5, cy + 0.07, t1, fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")
    A.text(X1 + 0.5, cy - 0.075, t2, fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")
ix, ic = X1 + 0.23, c
# icon 1: 3 x 4 well plate
cx0, cy0 = ix, CY[0]
rbox(cx0 - 0.17, cy0 - 0.12, 0.34, 0.24, fc="white", ec=S.tint(LABC[0], 0.1), r=0.025, z=2)
for r_ in range(3):
    for c_ in range(4):
        A.add_patch(Circle((cx0 - 0.105 + c_ * 0.07, cy0 + 0.065 - r_ * 0.065), 0.022,
                           fc=S.tint(LABC[0], 0.25 + 0.2 * ((r_ + c_) % 3) / 2), ec="none", zorder=3))
# icon 2: three vials at different fill levels
for k, lv in enumerate((0.9, 0.55, 0.3)):
    vx = ix - 0.125 + k * 0.095
    rbox(vx, CY[1] - 0.14, 0.065, 0.28, fc="white", ec=S.tint(LABC[1], 0.1), r=0.02, z=2)
    A.add_patch(Rectangle((vx + 0.006, CY[1] - 0.134), 0.053, 0.268 * lv, fc=S.tint(LABC[1], 0.3), ec="none", zorder=3))
# icon 3: hexagonal scaffold with three branches
hx, hy = ix - 0.03, CY[2] + 0.025
A.add_patch(RegularPolygon((hx, hy), 6, radius=0.075, orientation=0, fc=S.tint(LABC[2], 0.3), ec=S.tint(LABC[2], 0.0), lw=S.LW_AXIS, zorder=3))
for ang in (30, 150, 270):
    dx, dy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    A.plot([hx + 0.075 * dx, hx + 0.12 * dx], [hy + 0.075 * dy, hy + 0.12 * dy], color=S.tint(LABC[2], 0.0), lw=S.LW_AXIS, zorder=2)
    A.add_patch(Circle((hx + 0.145 * dx, hy + 0.145 * dy), 0.026, fc="white", ec=S.tint(LABC[2], 0.0), lw=S.LW_AXIS, zorder=3))

# --- a2: z-scored strips, row-aligned with the cards
X2, SC = 2.42, 0.16
A.text(1.80, AH - 0.02, "Within-experiment z-score", **SUB)
A.text(1.80, AH - 0.16, "mean 0, SD 1 before pooling", **SUBNOTE)
for cy, c in zip(CY, LABC):
    arrow(X1 + CW + 0.03, cy, 1.84, cy)
    A.plot([X2 - 3 * SC, X2 + 3 * SC], [cy - 0.13, cy - 0.13], color=S.LIGHT, lw=S.LW_AXIS, zorder=1)
    strip(X2, cy, SC, zsample(46), c)
A.plot([X2, X2], [CY[2] - 0.15, CY[0] + 0.14], color=S.LIGHT, lw=S.LW_RULE, ls=":", zorder=0)
for z_ in (-2, 0, 2):
    A.plot([X2 + z_ * SC] * 2, [CY[2] - 0.13, CY[2] - 0.165], color=S.INK, lw=S.LW_AXIS)
    A.text(X2 + z_ * SC, CY[2] - 0.185, f"{z_}", ha="center", va="top", fontsize=S.FS_TINY, color=S.INK)
A.text(X2 + 3 * SC + 0.02, CY[2] - 0.185, "z", ha="left", va="top", fontsize=S.FS_TINY, color=S.INK, style="italic")

# --- a3: same lipid, two libraries
X3, SC3 = 3.80, 0.15
A.text(3.24, AH - 0.02, "Library-composition shift", **SUB)
A.text(3.24, AH - 0.16, "same lipid, different z", **SUBNOTE)
for xd in (3.12, 4.42):
    A.plot([xd, xd], [0.18, AH - 0.04], color=S.FAINT, lw=S.LW_AXIS, zorder=0)
for yc, kind, zref, ttl in ((1.32, "right", ILLUSTRATIVE_Z[0], "Exploratory library"),
                            (0.60, "left", ILLUSTRATIVE_Z[1], "Optimized library")):
    A.text(3.24, yc + 0.255, ttl, fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")
    A.plot([X3 - 3 * SC3, X3 + 3 * SC3], [yc - 0.12, yc - 0.12], color=S.LIGHT, lw=S.LW_AXIS)
    strip(X3, yc, SC3, zsample(70, "norm" if kind == "left" else "gamma"), S.LIGHT, ms=1.6, jit=0.08)
    A.plot([X3, X3], [yc - 0.14, yc + 0.14], color=S.LIGHT, lw=S.LW_RULE, ls=":", zorder=0)
    A.plot([X3 + zref * SC3], [yc], marker="*", ms=7, color=CB["red"], mew=0, zorder=4)
    A.text(3.24, yc - 0.235, f"reference lipid  z = {zref:+.1f}".replace("+0.0", "0.0"), fontsize=S.FS_TINY,
           color=CB["red"], ha="left", va="center")

# ================================================================== b: UMAP of the whole corpus (unique ionizable lipids)
import colorsys
UX, UY, UW, UH = 4.62, 0.28, 2.54, 1.45
U = axin(UX, UY, UW, UH)
letter(4.52, 0.0, "b", "Ionizable lipid space (colour = publication)")
pubs = sorted(EMB.Publication_PMID.unique())
hue = {p_: colorsys.hsv_to_rgb((k_ * 0.6180339887) % 1.0, 0.55 + 0.30 * (k_ % 2), 0.88 - 0.22 * ((k_ // 2) % 2)) for k_, p_ in enumerate(pubs)}
order_ = np.random.default_rng(0).permutation(len(EMB))
U.scatter(EMB.x.values[order_], EMB.y.values[order_], s=0.55, c=[hue[p_] for p_ in EMB.Publication_PMID.values[order_]],
          linewidths=0, rasterized=True)
px_, py_ = EMB.x.values, EMB.y.values
x0_, x1_ = px_.min(), px_.max(); y0_, y1_ = py_.min(), py_.max()
padx, pady = 0.04 * (x1_ - x0_), 0.04 * (y1_ - y0_)
U.set_xlim(x0_ - padx, x1_ + padx); U.set_ylim(y0_ - pady, y1_ + pady)
U.set_xticks([]); U.set_yticks([]); U.set_xlabel("UMAP 1"); U.set_ylabel("UMAP 2")

# ================================================================== c: one lipid (SM-102): how the data represent it
SM_NAME = "SM-102"
sm_rows = D["vitro"][D["vitro"].IL_name == SM_NAME]
assert len(sm_rows) and sm_rows.IL_SMILES.nunique() == 1, "SM-102 must be one structure in the corpus"
SM_SMI = sm_rows.IL_SMILES.iloc[0]
sm_row = sm_rows.iloc[0]                                   # first SM-102 row: its formulation values are the example
mol = Chem.MolFromSmiles(SM_SMI)
FPV = RG.GetMorganGenerator(radius=2, fpSize=2048).GetCountFingerprintAsNumPy(mol)
Cp = axin(0, C_TOP, W, C_H); Cp.set_xlim(0, W); Cp.set_ylim(C_H, 0); Cp.axis("off")
letter(0.02, C_TOP - 0.02, "c", f"Example lipid representation: {SM_NAME}")
HEADC, ESTC, TAILC = CB["purple"], CB["green"], S.MID
RC = {"head": HEADC, "est": ESTC, "tail": TAILC}

# ---- roles: amine head (N + hydroxyethyl), ester linkers (C(=O)O), tails (everything else)
N_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N"]; assert len(N_idx) == 1; N0 = N_idx[0]
nb = {a.GetIdx(): [x.GetIdx() for x in a.GetNeighbors()] for a in mol.GetAtoms()}
subtree = lambda a, par: 1 + sum(subtree(c, a) for c in nb[a] if c != par)
isside = lambda c: len(nb[c]) == 1 and mol.GetAtomWithIdx(c).GetSymbol() == "O" and mol.GetBondBetweenAtoms(c, nb[c][0]).GetBondTypeAsDouble() == 2
arms = sorted(nb[N0], key=lambda c: subtree(c, N0)); head, lin, brn = arms; assert subtree(head, N0) < 6
role = {N0: "head"}
stack = [(head, N0)]
while stack:
    a, par = stack.pop(); role[a] = "head"; stack += [(c, a) for c in nb[a] if c != par]
for a in mol.GetAtoms():
    i = a.GetIdx()
    if i not in role and a.GetSymbol() == "C" and any(isside(n.GetIdx()) for n in a.GetNeighbors()):
        role[i] = "est"
        for n in a.GetNeighbors():
            if n.GetSymbol() == "O": role[n.GetIdx()] = "est"
for a in mol.GetAtoms(): role.setdefault(a.GetIdx(), "tail")


def walk(a, par):
    path, side = [a], []
    while True:
        ch = [c for c in nb[path[-1]] if c != (path[-2] if len(path) > 1 else par)]
        sd = [c for c in ch if isside(c)]; side += [(path[-1], c) for c in sd]
        main = [c for c in ch if c not in sd]
        if len(main) != 1: return path, side, main
        path.append(main[0])


# ---- layout on a 120-degree skeletal lattice (every bond one unit; zigzags at +-30 degrees): amine head to the left, the two linkers leaving the amine
# at 120 degrees to each other, the three tails running side by side with equal spacing
def lattice(p0, dirs, path):
    p = p0
    for a, d in zip(path, dirs):
        p = (p[0] + np.cos(np.radians(d)), p[1] + np.sin(np.radians(d))); pos[a] = p
    return p
zig = lambda n, d0: [d0 if k % 2 == 0 else -d0 for k in range(n)]
pos = {N0: (0.0, 0.0)}
hp, hs, _ = walk(head, N0); assert len(hp) == 3
lattice((0, 0), [210, 150, 210], hp)                         # CH2-CH2-OH up and to the left
bp, bs, bm = walk(brn, N0); assert len(bp) == 10 and len(bm) == 2          # branched linker: 7 CH2, C(=O), O, CH
xe, ye = lattice((0, 0), zig(10, -30), bp)
lp, ls, _ = walk(lin, N0)                                     # linear linker: stem down, then the zigzag below the branched tails
lattice((0, 0), [90, 30, 90] + zig(len(lp) - 3, 30), lp)
for c, d0, first in zip(bm, (-30, 30), (None, 90)):
    p2, _, _ = walk(c, bp[-1])
    lattice((xe, ye), ([first] + zig(len(p2) - 1, 30) if first else zig(len(p2), d0)), p2)
for (a, o) in ls + bs: pos[o] = (pos[a][0], pos[a][1] + 1.0)           # carbonyl oxygens point down, into free space
for (a, o) in hs: pos[o] = (pos[a][0], pos[a][1] + 1.0)
assert len(pos) == mol.GetNumAtoms()
xs_ = np.array([v[0] for v in pos.values()]); ys_ = np.array([v[1] for v in pos.values()])
BX0, BX1, BY0, BY1 = 0.16, 2.55, 0.30, 1.00
sc = min((BX1 - BX0) / (xs_.max() - xs_.min()), (BY1 - BY0) / (ys_.max() - ys_.min()))
ox = BX0 - sc * xs_.min(); oy = (BY0 + BY1) / 2 - sc * (ys_.max() + ys_.min()) / 2
P_ = {k: (ox + sc * v[0], oy + sc * v[1]) for k, v in pos.items()}
hetero = {a.GetIdx(): a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "C"}
for b in mol.GetBonds():
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); (x0, y0), (x1, y1) = P_[i], P_[j]
    rk = "head" if "head" in (role[i], role[j]) else ("est" if "est" in (role[i], role[j]) else "tail")
    dx, dy = x1 - x0, y1 - y0; L = np.hypot(dx, dy); ux, uy = dx / L, dy / L
    a0 = 0.045 if i in hetero else 0.0; a1 = 0.045 if j in hetero else 0.0
    sx, sy, ex, ey = x0 + ux * a0, y0 + uy * a0, x1 - ux * a1, y1 - uy * a1
    if b.GetBondTypeAsDouble() == 2:
        for k in (-1, 1): Cp.plot([sx - uy * 0.014 * k, ex - uy * 0.014 * k], [sy + ux * 0.014 * k, ey + ux * 0.014 * k], color=RC[rk], lw=0.85, solid_capstyle="round", zorder=3)
    else:
        Cp.plot([sx, ex], [sy, ey], color=RC[rk], lw=0.85, solid_capstyle="round", zorder=3)
for i, sym in hetero.items():
    x, y = P_[i]; oh = sym == "O" and len(nb[i]) == 1 and role[i] == "head"
    Cp.text(x, y, "OH" if oh else sym, fontsize=S.FS_SMALL, color=RC[role[i]], ha="center", va="center", fontweight="bold", zorder=4, bbox=dict(fc="white", ec="none", pad=0.4))
# colour-keyed group labels under the formula
lab_y = BY1 + 0.17
nx = P_[N0][0]
Cp.text(P_[hp[-1]][0] - 0.02, lab_y, "ionizable amine head", fontsize=S.FS_SMALL, color=HEADC, ha="left", va="center", fontweight="bold")
est_c = sorted([i for i in role if role[i] == "est" and mol.GetAtomWithIdx(i).GetSymbol() == "C"], key=lambda i: P_[i][0]); assert len(est_c) == 2
Cp.text(P_[est_c[-1]][0] - 0.30, lab_y, "ester linkers", fontsize=S.FS_SMALL, color=ESTC, ha="left", va="center", fontweight="bold")
tail_x1 = max(P_[i][0] for i in P_)
Cp.text(tail_x1, lab_y, "three tails", fontsize=S.FS_SMALL, color=TAILC, ha="right", va="center", fontweight="bold")

# ---- arrows from the structure into its representations
TRX, ROWY = 2.80, (0.38, 0.66, 0.99)
def arr(x0, y0, x1, y1, c=S.MID):
    Cp.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=S.LW_RULE, color=c, shrinkA=0, shrinkB=0, mutation_scale=5), zorder=2)
Cp.plot([BX1 + 0.05, TRX], [(BY0 + BY1) / 2 + 0.05] * 2, color=S.MID, lw=S.LW_RULE, zorder=2)
Cp.plot([TRX, TRX], [ROWY[0], ROWY[2]], color=S.MID, lw=S.LW_RULE, zorder=2)
for y in ROWY: arr(TRX, y, TRX + 0.20, y)
LX, CX0, CX1 = TRX + 0.26, 3.70, 5.82
for y, t in zip(ROWY, ("SMILES", "Fingerprint", "Descriptors")):
    Cp.text(LX, y, t, fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", fontweight="bold")
# SMILES string, each character coloured by the group of its atom
letters = [ch for ch in SM_SMI if ch.isalpha()]; assert len(letters) == mol.GetNumAtoms()
cw = 0.602 * S.FS_TINY / 72.0; per = int((CX1 - CX0) / cw); ai = -1; cols = []
for ch in SM_SMI:
    if ch.isalpha(): ai += 1; cols.append(RC[role[ai]])
    else: cols.append(RC[role[ai]] if ch == "=" else S.LIGHT)
for line in range(int(np.ceil(len(SM_SMI) / per))):
    for k, ch in enumerate(SM_SMI[line * per:(line + 1) * per]):
        Cp.text(CX0 + k * cw, ROWY[0] - 0.045 + line * 0.095, ch, fontsize=S.FS_TINY, family="DejaVu Sans Mono", color=cols[line * per + k], ha="left", va="center")
# count fingerprint: counts of local environments, one bar per set bit
nz = np.flatnonzero(FPV); mx = FPV.max(); fy = ROWY[1] + 0.10
Cp.plot([CX0, CX1], [fy, fy], color=S.LIGHT, lw=S.LW_AXIS, zorder=2)
for i_ in nz:
    xx = CX0 + (CX1 - CX0) * (i_ + 0.5) / 2048; Cp.plot([xx, xx], [fy, fy - 0.20 * FPV[i_] / mx], color=S.MID, lw=0.8, zorder=2)
# descriptors: chip = name + value from the first SM-102 row (8 of the 20 model descriptors), coloured by the structural group they describe
f_ = lambda c, nd=0: f"{float(sm_row[c]):,.{nd}f}"
DROWS = [[("heavy atoms " + f_("Heavy.Atoms"), TAILC), ("weight " + f_("Molecular.Weight"), TAILC), ("LogP " + f_("LogP", 1), TAILC), ("TPSA " + f_("Topological.Polar.Surface.Area"), TAILC)],
         [("basic N " + f_("num_protonatable_nitrogens"), HEADC), ("ester " + ("yes" if float(sm_row["has_ester"]) else "no"), ESTC), ("tail carbons " + f_("Num_carbon_in_tail"), TAILC), ("acceptors " + f_("Hydrogen.Bond.Acceptors"), TAILC)]]
for r_, row_ in enumerate(DROWS):
    cx = CX0; cy = ROWY[2] - 0.09 + r_ * 0.185
    for t, c in row_:
        w = text_w(t, S.FS_TINY) + 0.09
        Cp.add_patch(FancyBboxPatch((cx, cy - 0.075), w, 0.15, boxstyle="round,pad=0,rounding_size=0.07", fc=S.tint(S.MID, 0.85), ec=S.tint(S.MID, 0.3), lw=0.5, zorder=2))
        Cp.text(cx + w / 2, cy, t, fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=3)
        cx += w + 0.04
    assert cx - 0.04 <= CX1 + 0.05, ("descriptor row too wide", r_, cx)

# ---- formulation and context: separate inputs, not derived from the structure
FX = 6.04
Cp.plot([FX - 0.15, FX - 0.15], [0.26, 1.10], color=S.FAINT, lw=S.LW_AXIS, zorder=0)
Cp.text(FX, ROWY[0] - 0.12, "Formulation", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", fontweight="bold")
rat = np.array([float(sm_row[c]) for c in ("IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio")]); rat = rat / rat.sum()
FC = (HEADC, CB["sky"], CB["yellow"], CB["red"]); FW = 1.00; x_ = FX
for r_, c_, nm in zip(rat, FC, ("lipid", "helper", "chol.", "PEG")):
    Cp.add_patch(Rectangle((x_, ROWY[0] - 0.015), FW * r_, 0.10, fc=c_, ec="white", lw=0.4, zorder=2)); x_ += FW * r_
x_ = FX
for c_, nm in zip(FC, ("lipid", "helper", "chol.", "PEG")):
    Cp.add_patch(Rectangle((x_, ROWY[0] + 0.145), 0.035, 0.035, fc=c_, ec="none")); Cp.text(x_ + 0.05, ROWY[0] + 0.165, nm, fontsize=S.FS_TINY, color=S.MID, ha="left", va="center"); x_ += 0.06 + text_w(nm, S.FS_TINY) + 0.05
Cp.text(FX, ROWY[2] - 0.18, "Context", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", fontweight="bold")
cx = FX
for t in ("cell type", "cargo", "dose"):
    w = text_w(t, S.FS_TINY) + 0.09
    Cp.add_patch(FancyBboxPatch((cx, ROWY[2] - 0.075), w, 0.15, boxstyle="round,pad=0,rounding_size=0.07", fc=S.tint(S.MID, 0.85), ec=S.tint(S.MID, 0.3), lw=0.5, zorder=2))
    Cp.text(cx + w / 2, ROWY[2], t, fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=3); cx += w + 0.05

# ================================================================== d: corpus size, total / in vitro / in vivo
R2T, R2H = 2.74 + SHIFT, 0.98
B = axin(0.62, R2T, 3.95, R2H)
letter(0.02, R2T - 0.30, "d", "Corpus size")
gcol = {"Total": S.MID, "In vitro": col["vitro"], "In vivo": col["vivo"]}
shade = [0.0, 0.38, 0.68]                                    # data points, LNPs, ionizable lipids: dark to light
BW, GW = 0.27, 1.0
for gi, g in enumerate(SIZE.columns):
    for mi, m in enumerate(SIZE.index):
        x = gi * GW + (mi - 1) * (BW + 0.03)
        v = SIZE.loc[m, g]
        B.bar(x, v, width=BW, color=S.tint(gcol[g], shade[mi]))
        B.text(x, v + SIZE.values.max() * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK)
B.set_xlim(-0.62, 2 * GW + 0.62); B.set_ylim(0, SIZE.values.max() * 1.12)
B.set_xticks(np.arange(3) * GW); B.set_xticklabels(list(SIZE.columns)); B.tick_params(axis="x", length=0)
B.yaxis.set_major_formatter(thousands); B.set_yticks([0, 20000, 40000, 60000]); B.set_ylabel("Count")
for mi, m in enumerate(SIZE.index):                          # neutral key: shade = measure
    yk = 0.97 - mi * 0.105
    B.add_patch(Rectangle((0.70, yk - 0.035), 0.03, 0.06, transform=B.transAxes, fc=S.tint(S.MID, shade[mi]), ec="none", clip_on=False))
    B.text(0.74, yk, m, transform=B.transAxes, ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK)
B.text(0.995, 0.60, f"Each LNP and lipid is counted once in Total;\n{shared_lnp:,} LNPs and {shared_lip:,} lipids occur in both arms",
       transform=B.transAxes, ha="right", va="top", fontsize=S.FS_TINY, color=S.MID, linespacing=1.4)

# ================================================================== c: experiments per year
Cc = axin(5.45, R2T, 1.68, R2H)
letter(4.99, R2T - 0.30, "e", "Experiments per year")
yrs = np.arange(EXP.yr.min(), EXP.yr.max() + 1)
cnt = EXP.groupby(["yr", "cat"]).size().unstack(fill_value=0).reindex(index=yrs, columns=["vitro", "vivo", "both"], fill_value=0)
BOTHC = S.MID
_bot = np.zeros(len(yrs))
for k, c_ in (("vitro", col["vitro"]), ("vivo", col["vivo"]), ("both", BOTHC)):
    Cc.bar(yrs, cnt[k], width=0.78, bottom=_bot, color=c_); _bot = _bot + cnt[k].values
recent = int(cnt.loc[2023:].values.sum()); tot_e = int(cnt.values.sum())
assert tot_e == n_exp
Cc.text(0.02, 0.98, f"2023\u20132026: {recent} of {tot_e}\nexperiments", transform=Cc.transAxes, ha="left", va="top",
        fontsize=S.FS_SMALL, color=S.MID, linespacing=1.4)
for i_, (k, lab) in enumerate((("vitro", "In vitro only"), ("vivo", "In vivo only"), ("both", "Both arms"))):
    yk = 0.66 - 0.115 * i_
    Cc.add_patch(Rectangle((0.03, yk - 0.035), 0.05, 0.075, transform=Cc.transAxes, fc=(col.get(k, BOTHC)), ec="none"))
    Cc.text(0.11, yk, lab, transform=Cc.transAxes, ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK)
Cc.set_xticks([2010, 2015, 2020, 2025]); Cc.set_ylim(0, (cnt.sum(axis=1)).max() * 1.12); Cc.set_xlim(yrs.min() - 0.8, yrs.max() + 0.8)
Cc.set_ylabel("Experiments"); Cc.set_xlabel("Year")

# ================================================================== row 3: d size, e cell lines, f cargo
CT = 4.48 + SHIFT; CH = 1.10
# ---- d: experiment sizes
NXMAX = max(D[w].Experiment_ID.nunique() for w in D) * 1.06
C = axin(0.62, CT, 1.22, CH)
letter(0.02, CT - 0.26, "f", "Experiment sizes")
for w in ("vitro", "vivo"):
    c = D[w].groupby("Experiment_ID").size().sort_values(ascending=False).values
    C.plot(np.arange(1, len(c) + 1), c, "o", ms=1.9, color=col[w], zorder=3)
    C.axhline(np.median(c), color=S.tint(col[w], 0.35), lw=S.LW_RULE, ls="--", zorder=1)
    if w == "vitro":
        C.text(NXMAX - 1, np.median(c) * 1.2, f"median {int(np.median(c)):,}", fontsize=S.FS_SMALL, color=col[w], ha="right", va="bottom")
        yv = 0.99
    else:
        C.text(1.5, np.median(c) / 1.2, f"median {int(np.median(c)):,}", fontsize=S.FS_SMALL, color=col[w], ha="left", va="top")
        yv = 0.76
    C.text(0.99, yv, f"{'In vitro' if w == 'vitro' else 'In vivo'}: n = {len(c)} experiments", transform=C.transAxes,
           ha="right", va="top", fontsize=S.FS_SMALL, color=col[w])
    C.text(0.99, yv - 0.095, f"range {c.min():,}\u2013{c.max():,} rows", transform=C.transAxes, ha="right", va="top",
           fontsize=S.FS_TINY, color=col[w])
C.set_yscale("log"); C.set_ylim(5, 2.2e5); C.set_xlim(0, NXMAX)
C.set_yticks([10, 100, 1000, 10000]); C.yaxis.set_major_formatter(thousands)
C.yaxis.set_minor_formatter(plt.NullFormatter()); C.yaxis.set_minor_locator(plt.NullLocator())
C.set_xlabel("Experiments ranked by size"); C.set_ylabel("Rows per experiment")
# ---- e: cell lines
Dd = axin(2.74, CT, 0.90, CH)
letter(1.96, CT - 0.26, "g", "Model type")
Dd.text(0, 1.0, "In vitro cell lines", transform=Dd.transAxes + __import__("matplotlib").transforms.ScaledTranslation(0, 0.03, fig.dpi_scale_trans), ha="left", va="bottom", fontsize=S.FS_SMALL, color=col["vitro"])
vc = D["vitro"].Model_type.value_counts().reset_index(); vc.columns = ["m", "n"]
vc = vc.sort_values(["n", "m"], ascending=[False, True])
cut = vc.n.iloc[7]
top = vc[vc.n >= cut]; other = vc.n.sum() - top.n.sum(); tie = vc[vc.n == cut]
nice = lambda m: {"BMDC_mouse_primary": "BMDC (primary)"}.get(m, m.replace("_", " "))
names = [nice(m) for m in top.m] + [f"Other ({len(vc) - len(top)} lines)"]; vals = list(top.n) + [other]
yy = np.arange(len(names))
Dd.barh(yy, vals, height=0.66, color=[col["vitro"]] * len(top) + [S.tint(col["vitro"], 0.6)])
for i, v in enumerate(vals):
    Dd.text(v + max(vals) * 0.04, i, f"{v:,}", va="center", fontsize=S.FS_SMALL)
Dd.set_yticks(yy); Dd.set_yticklabels(names); Dd.invert_yaxis(); Dd.tick_params(axis="y", length=0)
Dd.set_xlim(0, max(vals) * 1.50); Dd.set_ylim(len(names) - 0.4, -0.6)
Dd.xaxis.set_major_formatter(thousands); Dd.set_xticks([0, 10000]); Dd.set_xlabel("In vitro rows")
Dd.axhline(len(top) - 0.5, color=S.FAINT, lw=S.LW_AXIS, zorder=0)
tie_note = None
if len(tie) > 1:
    tie_note = f"{len(tie)} lines ({', '.join(tie.m)}) tie at the 8th-ranked count {int(cut):,}, so all are shown ({len(top)} bars)"
# ---- g: in vivo mouse strain (Model_type; the in vivo counterpart of f)
Gm = axin(4.32, CT, 0.80, CH)
mv = D["vivo"].Model_type.value_counts().reset_index(); mv.columns = ["m", "n"]
mv = mv.sort_values(["n", "m"], ascending=[False, True])
strain = {"Mouse_B6": "B6", "Mouse_APOEko": "APOE-KO", "Mouse_BALBc": "BALB/c", "Mouse_ICR": "ICR", "Mouse_Ai14": "Ai14",
          "Mouse_Ai9": "Ai9", "Mouse_CD1": "CD-1", "Mouse_unspecified": "Unspecified"}
assert set(mv.m) <= set(strain), f"unlabelled strain: {set(mv.m) - set(strain)}"
gy = np.arange(len(mv))
Gm.barh(gy, mv.n.values, height=0.66, color=col["vivo"])
for i, v in enumerate(mv.n.values):
    Gm.text(v + mv.n.max() * 0.05, i, f"{v:,}", va="center", fontsize=S.FS_SMALL)
Gm.set_yticks(gy); Gm.set_yticklabels([strain[m] for m in mv.m]); Gm.invert_yaxis(); Gm.tick_params(axis="y", length=0)
Gm.set_xlim(0, mv.n.max() * 1.45); Gm.set_ylim(len(mv) - 0.4, -0.6)
Gm.text(0, 1.0, "In vivo mouse strains", transform=Gm.transAxes + __import__("matplotlib").transforms.ScaledTranslation(0, 0.03, fig.dpi_scale_trans), ha="left", va="bottom", fontsize=S.FS_SMALL, color=col["vivo"])
Gm.xaxis.set_major_formatter(thousands); Gm.set_xticks([0, 2000]); Gm.set_xlabel("In vivo rows")
# ---- h: cargo pies. Gene editing (base editor, Cas9 mRNA + sgRNA, Cas9 RNP) is its own class: the Cargo column
# records the molecule (a base editor or Cas9 mRNA is "mRNA"), Cargo_type records the payload.
letter(5.28, CT - 0.26, "h", "Nucleic acid cargo")
GENE_EDIT = {"base_editor", "Cas9_RNP", "Cas9_mRNA_TTR_sgRNA"}
for w in D:
    miss = {t for t in D[w].Cargo_type.unique() if re.search(r"cas|crispr|base_edit|sgrna|prime_edit|zfn|talen", t, re.I)} - GENE_EDIT
    assert not miss, f"gene-editing payload not classified: {miss}"
    D[w]["CargoClass"] = np.where(D[w].Cargo_type.isin(GENE_EDIT), "Gene editing", D[w].Cargo)
ge_rows = {w: int(D[w].Cargo_type.isin(GENE_EDIT).sum()) for w in D}
ge_exp = ALL[ALL.Cargo_type.isin(GENE_EDIT)].Experiment_ID.nunique(); ge_pub = ALL[ALL.Cargo_type.isin(GENE_EDIT)].Publication_PMID.nunique()
cg = pd.DataFrame({w: D[w].CargoClass.value_counts(normalize=True) for w in D}).fillna(0)
base_cats = ["mRNA", "pDNA", "siRNA", "Gene editing"]
cats = base_cats + sorted(set(cg.index) - set(base_cats))
cg = cg.reindex(cats).fillna(0)
ccol = {"mRNA": CB["blue"], "pDNA": CB["purple"], "siRNA": CB["green"], "Gene editing": CB["sky"]}
for k in cats:
    ccol.setdefault(k, CB["yellow"])
pct = lambda x: "<0.1%" if x < 0.0005 else f"{x * 100:.1f}%"      # one decimal place
PD = 0.62                                                   # pie diameter, inches
for w, ytop_, nm in (("vitro", CT + 0.14, "In vitro"), ("vivo", CT + 0.14 + PD + 0.12, "In vivo")):
    P = axin(6.20, ytop_, PD, PD); P.set_xlim(-1, 1); P.set_ylim(-1, 1); P.axis("off")
    v = cg.loc[cats, w].values
    P.pie(v, colors=[ccol[k] for k in cats], startangle=0, counterclock=True, radius=1.0,
          wedgeprops=dict(linewidth=0.6, edgecolor="white"))
    P.text(-1.22, 0.0, f"{nm}\nn = {len(D[w]):,}", ha="right", va="center", fontsize=S.FS_TICK, color=S.INK, linespacing=1.35)
    cum = np.concatenate([[0], np.cumsum(v)])
    small = []
    for k_, k in enumerate(cats):
        mid = np.radians(360 * (cum[k_] + v[k_] / 2))
        if v[k_] >= 0.20:                                   # dominant slice: label well inside the disc, not on the rim
            lx, ly = (0.0, 0.32) if v[k_] > 0.5 else (0.60 * np.cos(mid), 0.60 * np.sin(mid))
            P.text(lx, ly, pct(v[k_]), ha="center", va="center", color="white", fontsize=S.FS_SMALL)
        elif v[k_] > 0:
            small.append((k, v[k_], mid))
    for n_, (k, vv, mid) in enumerate(small):               # small slices: leader to a label column right of the pie
        ty = 0.0 if len(small) == 1 else -0.50 + n_ * 1.0 / (len(small) - 1)
        P.plot([1.0 * np.cos(mid), 1.28], [1.0 * np.sin(mid), ty], color=ccol[k], lw=S.LW_AXIS, clip_on=False, solid_capstyle="butt")
        P.text(1.34, ty, pct(vv), ha="left", va="center", color=ccol[k], fontsize=S.FS_SMALL, clip_on=False)
xk = 5.46
for k_, k in enumerate(cats):                               # legend
    if k_: xk += 0.065 + text_w(cats[k_ - 1], S.FS_SMALL) + 0.10
    fig.patches.append(Rectangle((xk / W, 1 - (CT - 0.02) / H), 0.045 / W, 0.045 / H * 1.0, transform=fig.transFigure, fc=ccol[k], ec="none"))
    fig.text((xk + 0.065) / W, 1 - (CT - 0.02 - 0.0225) / H, k, fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")

# ================================================================== footnote
# no footnote on the figure: the caveats live in the caption, printed here for it
print("GENE EDITING rows", ge_rows, "experiments", ge_exp, "publications", ge_pub)
print("CAPTION CAVEATS:", f"corpus {TAG} {n_rows:,} rows, {n_exp} experiments, {n_pub} publications, {n_lab} laboratories; {both} experiments ({both_pmid} publications) in both arms; "
      f"UMAP {UMAP_PARAMS}; LNP = unique ionizable lipid + all other components + molar ratios, blank counted as a value; "
      f"year from the Experiment_ID tag, an experiment in both arms counted once, in its own category; {tie_note}")
here = os.path.join(FIG, "fig1_study_design")


def save_flush(fig, stem, pad=0.07, dpi=400):
    """Save PDF + PNG cropped so the INK has the same margin (`pad`, inches) on all four sides.
    matplotlib's tight bbox includes invisible text extents, so measure the rendered ink and crop to that."""
    import io
    from PIL import Image
    from matplotlib.transforms import Bbox
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    t = 0.02                                                   # savefig.pad_inches used by the preset's tight crop
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
    g = np.array(Image.open(buf).convert("L")); h_, w_ = g.shape
    ys, xs = np.where(g < 250)
    mL, mR, mT, mB = xs.min() / dpi, (w_ - 1 - xs.max()) / dpi, ys.min() / dpi, (h_ - 1 - ys.max()) / dpi
    bb = Bbox([[tb.x0 - t + mL - pad, tb.y0 - t + mB - pad], [tb.x1 + t - mR + pad, tb.y1 + t - mT + pad]])
    fig.savefig(f"{stem}.pdf", bbox_inches=bb); fig.savefig(f"{stem}.png", bbox_inches=bb, dpi=dpi)


save_flush(fig, here)
print("ok")
print("rows", n_rows, "exp", n_exp, "labs", n_lab, "pubs", n_pub, "both", both, both_pmid)
print(SIZE.to_string()); print("shared LNPs", shared_lnp, "shared lipids", shared_lip, "| recent", recent, tot_e, "| tie:", tie_note)
