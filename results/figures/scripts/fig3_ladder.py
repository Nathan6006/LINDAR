"""Result 4 figure: the generalization ladder (five rungs, two kinds of rung, the chemical-distance confound drawn, published models).

a  overview key: the five splits as miniature experiment x lipid blocks, grouped as chemical overlap removed / provenance removed
b  matrix: what each split's test rows still share with training (experiment, laboratory, same lipid, nearest similarity >= 0.80, median nearest similarity)
c  the XGBoost baseline across the five rungs on all three metrics (hit percentile, capture, within-experiment Spearman), seed 7, 95% lab-bootstrap rules, chance references; the drop and the flattening are annotated
d  generality: every experiment's hit percentile at the random and the whole-experiment rung (slope chart)
e  hit-level nearest-training Tanimoto per rung (the confound), share of hits less similar than x, 95% lab-bootstrap bands, axis starting at Tanimoto 1
f  published models (LiON, AGILE) on the same rungs and folds -- status is read from ladder7_results.csv and printed on the panel

Every plotted number comes from fig3_ladder_cache.npz (fig3_ladder_build_cache.py asserts it against generalization_analysis/results/*.csv).
Nothing is typed in except layout and schematic geometry (panel a's block diagram is a drawing, not data).
Run: python3 -I figures/scripts/fig3_ladder_build_cache.py ; python3 -I figures/scripts/fig3_ladder.py
"""
import os, sys, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))
import numpy as np
import paper_plot_style as S
from paper_plot_style import plt, CB
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.transforms as mtrans

C = np.load(os.path.join(FIG, "cache", "fig3_ladder_cache.npz"), allow_pickle=True)
RUNGS = [str(x) for x in C["rungs"]]; L = C["ladder"]                       # (metric, arm, rung, [value, lo, hi])
PEX, STRIP, XG, ECDF, MAT = C["pex"], C["strip"], C["xg"], C["ecdf"], C["mat"]; N_TEST = int(C["n_test"])
E_STATUS = [str(x) for x in C["e_status"]]; PUBV, PUBN, PUBF = C["pubv"], C["pubn"], C["pubf"]; PUBARMS = [str(x) for x in C["pub_arms"]]
PUBR, DROPR, STEPR, FDR, EXCLR = C["pubv_rho"], C["dropp_rho"], C["stepp_rho"], int(C["fd_rho"]), [bool(x) for x in C["excl_rho"]]      # primary metric: within-experiment Spearman rho
DROPP, STEPP = C["dropp"], C["stepp"]
DROP, STEP, FD = C["drop"], C["step_exp_lab"], C["frac_down"]      # DROP (arm, rung 2..5, [est, lo, hi]); STEP (arm, [est, lo, hi])
NR = len(RUNGS); XT = np.arange(NR)
NAME = ["random", "exact molecule", "Butina 0.7", "whole experiment", "whole laboratory"]
NUM = ["1", "2", "3", "4", "5"]
GRP = ["none", "chem", "chem", "prov", "prov"]
GC = {"none": "#4D4D4D", "chem": CB["green"], "prov": CB["purple"]}
TXC = {"none": "#4D4D4D", "chem": "#00785A", "prov": "#9A4C7C"}      # darker text variants of the group hues (contrast on the tinted bands)
RC = [GC[g] for g in GRP]
# model colours (panels b, c, e)
MC = {"mse": CB["blue"], "pub_lion": S.INK, "pub_agile_mordred": CB["sky"]}
MK = {"mse": "o", "pub_lion": "s", "pub_agile_mordred": "^"}
ML = {"mse": "XGBoost baseline", "pub_lion": "LiON", "pub_agile_mordred": "AGILE + Mordred"}

W, H = S.W2, 6.70
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1], zorder=20); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)


def axin(x, ytop, w, h, **k):
    return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **k)


def letter(x, y, t, title=None):
    ov.text(x, y, t, fontsize=S.FS_PANEL, fontweight="bold", color=S.INK, ha="left", va="top")
    if title: ov.text(x + 0.17, y + 0.012, title, fontsize=S.FS, color=S.INK, ha="left", va="top")


def shade_groups(ax, x0=-0.5, x1=NR - 0.5):
    ax.axvspan(0.5, 2.5, color=S.tint(GC["chem"], 0.90), lw=0, zorder=0)
    ax.axvspan(2.5, 4.5, color=S.tint(GC["prov"], 0.90), lw=0, zorder=0)


def rung_ticks(ax, names=True, fs=S.FS_TICK):
    ax.set_xticks(XT); ax.set_xlim(-0.5, NR - 0.5)
    if names:
        ax.set_xticklabels([f"{NUM[i]}\n{NAME[i].replace(' ', chr(10))}" for i in range(NR)], fontsize=S.FS_SMALL, linespacing=1.15)
    else:
        ax.set_xticklabels(NUM, fontsize=S.FS_SMALL)
    for t, g in zip(ax.get_xticklabels(), GRP): t.set_color(S.INK)


# ================================================================== a: one-glance diagram (lipid data -> three models -> skill falls over five splits)
letter(0.0, 0.0, "a", "Evaluation design: three models, five hold-out splits")


def block_icon(x0, y0, w, h, held, ncol=6, nrow=4, color="#4D4D4D"):
    cw_, ch_ = w / ncol, h / nrow; occ = np.random.RandomState(5).rand(nrow, ncol) < 0.85
    for r_ in range(nrow):
        for c_ in range(ncol):
            if occ[r_, c_]:
                ov.add_patch(Rectangle((x0 + c_ * cw_, y0 + r_ * ch_ + (0.012 if r_ >= 2 else 0)), cw_ * 0.80, ch_ * 0.74, fc=(color if held(r_, c_) else "#D9D9D9"), ec="none", zorder=2))


RY, RH = [0.36, 0.84, 1.32], 0.42
CARDW = 0.76
LIPC = CB["orange"]
ov.text(CARDW / 2, 0.31, "lipid data", fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom", fontweight="bold")
for y0 in RY: ov.add_patch(FancyBboxPatch((0.0, y0), CARDW, RH, boxstyle="round,pad=0,rounding_size=0.04", fc="#F3F3F3", ec="none", zorder=1))
# 1 structure: a lipid, one head and two tails
yc = RY[0] + RH / 2
ov.add_patch(plt.Circle((0.15, yc - 0.10), 0.048, fc=LIPC, ec="none", zorder=3))
for sgn_, x_ in ((-1, 0.125), (1, 0.175)):
    ty = np.linspace(yc - 0.06, yc + 0.17, 7); tx = x_ + sgn_ * 0.012 * np.array([0, 1, -1, 1, -1, 1, 0]) * 0.8 + sgn_ * 0.012
    ov.plot(tx, ty, color=S.tint(LIPC, 0.1), lw=1.0, solid_capstyle="round", zorder=3)
ov.text(0.32, yc, "structure", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center")
# 2 formulation: component ratios as stacked bars
yc = RY[1] + RH / 2
FC_ = [LIPC, CB["sky"], "#B0B0B0", CB["yellow"]]
for k, fr in enumerate(((0.38, 0.22, 0.28, 0.12), (0.30, 0.30, 0.30, 0.10))):
    x_ = 0.04
    for fw, fcol in zip(fr, FC_):
        ov.add_patch(Rectangle((x_, yc - 0.105 + k * 0.115), 0.23 * fw, 0.085, fc=fcol, ec="white", lw=0.3, zorder=3)); x_ += 0.23 * fw
ov.text(0.32, yc, "formulation", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center")
# 3 context: an assay plate (wells; one well lit)
yc = RY[2] + RH / 2
ov.add_patch(FancyBboxPatch((0.035, yc - 0.085), 0.25, 0.17, boxstyle="round,pad=0,rounding_size=0.025", fc="white", ec=S.MID, lw=0.7, zorder=3))
for r_ in range(2):
    for c_ in range(4):
        lit = (r_, c_) in ((0, 1), (1, 2), (1, 3))
        ov.add_patch(plt.Circle((0.075 + c_ * 0.058, yc - 0.035 + r_ * 0.07), 0.021, fc=(CB["sky"] if lit else "#EFEFEF"), ec=(CB["sky"] if lit else S.LIGHT), lw=0.5, zorder=4))
ov.text(0.32, yc, "context", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center")
# merge arrow into the three models
mx_ = CARDW + 0.07
ov.plot([mx_, mx_], [RY[0] + RH / 2, RY[2] + RH / 2], color=S.MID, lw=0.9, zorder=2, solid_capstyle="round")
for y0 in RY: ov.plot([CARDW + 0.01, mx_], [y0 + RH / 2, y0 + RH / 2], color=S.MID, lw=0.9, zorder=2)
ov.annotate("", xy=(mx_ + 0.12, RY[1] + RH / 2), xytext=(mx_, RY[1] + RH / 2), arrowprops=dict(arrowstyle="-|>", color=S.MID, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
# the three models
MOD = [("mse", "XGBoost", "tree"), ("pub_lion", "LiON", "graph"), ("pub_agile_mordred", "AGILE", "net")]
MBX, MBW = mx_ + 0.14, 0.62
ov.text(MBX + MBW / 2, 0.31, "three models", fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom", fontweight="bold")
for k, (arm, nm, kind) in enumerate(MOD):
    y0 = RY[k]
    ov.add_patch(FancyBboxPatch((MBX, y0), MBW, RH, boxstyle="round,pad=0,rounding_size=0.05", fc=S.tint(MC[arm], 0.90), ec=MC[arm], lw=0.9, zorder=2))
    ov.text(MBX + 0.06, y0 + RH / 2, nm, fontsize=S.FS_TINY, color=S.INK, ha="left", va="center", fontweight="bold", zorder=3)
    gx, gy = MBX + MBW - 0.145, y0 + RH / 2
    if kind == "tree":
        pts = [(0, -0.11), (-0.07, -0.02), (0.07, -0.02), (-0.11, 0.10), (-0.03, 0.10), (0.03, 0.10), (0.11, 0.10)]; ed = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    elif kind == "graph":
        pts = [(-0.11, 0.05), (-0.02, -0.09), (0.10, -0.03), (0.08, 0.09), (-0.01, 0.02)]; ed = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3)]
    else:
        pts = [(-0.11, -0.08), (-0.11, 0.0), (-0.11, 0.08), (0.0, -0.05), (0.0, 0.05), (0.11, 0.0)]; ed = [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 5), (4, 5)]
    sc_ = 0.7 if kind == "tree" else 0.8
    pts = [(sc_ * p[0], sc_ * p[1]) for p in pts]
    for i_, j_ in ed: ov.plot([gx + pts[i_][0], gx + pts[j_][0]], [gy + pts[i_][1], gy + pts[j_][1]], color=S.tint(MC[arm], 0.25), lw=0.6, zorder=3)
    ov.scatter([gx + p[0] for p in pts], [gy + p[1] for p in pts], s=4.0, color=MC[arm], zorder=4, lw=0)
    ov.annotate("", xy=(MBX + MBW + 0.15, y0 + RH / 2), xytext=(MBX + MBW + 0.02, y0 + RH / 2), arrowprops=dict(arrowstyle="-|>", color=MC[arm], lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
# skill falls over the five splits
SPX = MBX + MBW + 0.17; SPW = 2.70 - SPX
spk = axin(SPX, RY[0], SPW, 0.98)
spk.set_xlim(-0.5, NR - 0.5); spk.set_ylim(-0.03, 0.56); spk.axvspan(0.5, 2.5, color=S.tint(GC["chem"], 0.90), lw=0); spk.axvspan(2.5, 4.5, color=S.tint(GC["prov"], 0.90), lw=0)
spk.axhline(0.0, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)))
curves = {"mse": L[2, 0, :, 0]}
for ai, a_ in enumerate(PUBARMS):
    if a_ != "mse": curves[a_] = PUBR[ai, :, 0]
for a_ in ("mse", "pub_lion", "pub_agile_mordred"):
    spk.plot(XT, curves[a_], color=MC[a_], lw=1.1, marker=MK[a_], ms=2.6, mec="white", mew=0.2, zorder=3)
for sp in spk.spines.values(): sp.set_visible(False)
spk.set_xticks([]); spk.set_yticks([])
ov.text(SPX + SPW / 2, 0.31, "Spearman \u03c1", fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom", fontweight="bold")
HELDX = {0: lambda r_, c_: (r_, c_) in ((0, 1), (1, 4), (2, 2), (3, 5), (2, 0)), 1: lambda r_, c_: c_ in (1, 4), 2: lambda r_, c_: c_ in (2, 3), 3: lambda r_, c_: r_ == 3, 4: lambda r_, c_: r_ in (0, 1)}
SY0 = RY[0] + 0.98 + 0.10
for i in range(NR):
    xc = SPX + (i + 0.5) / NR * SPW
    block_icon(xc - 0.07, SY0, 0.14, 0.13, HELDX[i], 6, 4, GC[GRP[i]])
    ov.text(xc, SY0 + 0.24, NUM[i], fontsize=S.FS_SMALL, color=TXC[GRP[i]], ha="center", va="center", fontweight="bold")
for g, i0, i1, glab in (("chem", 1, 2, "chemistry"), ("prov", 3, 4, "provenance")):
    xa, xb = SPX + i0 / NR * SPW + 0.015, SPX + (i1 + 1) / NR * SPW - 0.015
    ov.add_patch(Rectangle((xa, SY0 + 0.34), xb - xa, 0.03, fc=GC[g], ec="none")); ov.text((xa + xb) / 2, SY0 + 0.39, glab + "\nremoved", fontsize=S.FS_TINY, color=TXC[g], ha="center", va="top", linespacing=1.15)
A_BOT = SY0 + 0.39 + 0.19

# ================================================================== b: matrix, what the test rows still share with training
MX = 2.78
letter(MX, 0.0, "b", "What the test rows still share with training")
CWB, CHB = 0.62, 0.245
MX0 = MX + 1.28                      # first cell x
MY0 = 0.58
COLS_ = ["Experiment\nseen", "Laboratory\nseen", "Same lipid\nseen", "Nearest sim.\n\u2265 0.80", "Median\nnearest sim."]
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("m", ["#F7FAFC", "#BBD7EA", "#5E9CC9", "#1F5F99"])
for j, ctxt in enumerate(COLS_):
    ov.text(MX0 + j * CWB + CWB / 2, MY0 - 0.04, ctxt, fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom", linespacing=1.25)
for i in range(NR):
    yy = MY0 + i * CHB + (0.035 if i >= 3 else 0.0) + (0.0)
    tn = ov.text(MX0 - 0.15, yy + CHB / 2, NAME[i], fontsize=S.FS_SMALL, color=S.INK, ha="right", va="center")
    wn = tn.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    ov.text(MX0 - 0.15 - wn - 0.10, yy + CHB / 2, NUM[i], fontsize=S.FS_SMALL, color=TXC[GRP[i]], ha="right", va="center", fontweight="bold")
    for j in range(5):
        v = float(MAT[i, j]); x0 = MX0 + j * CWB
        ov.add_patch(Rectangle((x0, yy), CWB - 0.02, CHB - 0.02, fc=CMAP(v), ec="none", zorder=2))
        txt = f"{v:.2f}" if j == 4 else f"{v * 100:.0f}%"
        ov.text(x0 + (CWB - 0.02) / 2, yy + (CHB - 0.02) / 2, txt, fontsize=S.FS_SMALL, color=("white" if v > 0.55 else S.INK), ha="center", va="center", zorder=3)
yb_ = MY0 + 5 * CHB + 0.035
for g, i0, i1 in (("chem", 1, 2), ("prov", 3, 4)):
    ya_ = MY0 + i0 * CHB + (0.035 if i0 >= 3 else 0); yb2 = MY0 + i1 * CHB + (0.035 if i1 >= 3 else 0) + CHB - 0.02
    ov.plot([MX0 - 0.05, MX0 - 0.05], [ya_, yb2], color=GC[g], lw=1.2, solid_capstyle="butt")
ov.plot([MX0 - 0.05, MX0 - 0.05], [MY0, MY0 + CHB - 0.02], color=GC["none"], lw=1.2, solid_capstyle="butt")
ov.text(MX + 0.14, yb_ + 0.01, f"share of the {N_TEST:,} test rows of the 69 scored experiments; sim. = count-ECFP4 Tanimoto to the nearest training molecule", fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")
TOP_END = max(yb_ + 0.14, A_BOT)
MN = "\u2212"                              # typographic minus

# ================================================================== c: the baseline ladder, three metrics
HB_ = 1.18
R2 = TOP_END + 0.40                      # top of row-2 axes
letter(0.0, R2 - 0.37, "c", "The XGBoost baseline falls on all three metrics as the split removes provenance")
SUBX = [(0.58, 1.70), (2.85, 0.90), (4.30, 0.90)]
SUBM = [(2, "Within-experiment Spearman \u03c1", 0.0, (-0.03, 0.70)), (0, "Hit percentile", 0.5, (0.44, 0.88)), (1, "Capture of hits\nin top 10%", 0.10, (0.0, 0.42))]
BAX = []
for (x0, w0), (mi, lab, ch, yl) in zip(SUBX, SUBM):
    ax = axin(x0, R2, w0, HB_); BAX.append(ax); shade_groups(ax)
    ax.axhline(ch, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
    v, lo, hi = L[mi, 0, :, 0], L[mi, 0, :, 1], L[mi, 0, :, 2]
    ax.plot(XT, v, color=S.tint(MC["mse"], 0.5), lw=S.LW_LINE, ls=(0, (3, 2)), zorder=2)
    for x_, l_, h_ in zip(XT, lo, hi): S.interval(ax, l_, h_, x_, horizontal=False, color=S.tint(MC["mse"], 0.35), zorder=2.5)
    ax.plot(XT, v, MK["mse"], color=MC["mse"], ms=3.6, mec="white", mew=0.4, zorder=3)
    ax.set_xlim(-0.5, NR - 0.5); ax.set_xticks(XT); ax.set_xticklabels(NUM, fontsize=S.FS_SMALL); ax.set_ylim(*yl)
    if mi == 2:
        ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_ylabel("Spearman \u03c1")
    ax.text(0.5, 1.03, lab, fontsize=S.FS_SMALL, color=S.INK, ha="center", va="bottom", transform=ax.transAxes, linespacing=1.3)
    ax.text(NR - 0.5, ch, "chance", fontsize=S.FS_TINY, color=S.MID, ha="right", va="bottom")
b = BAX[0]
b.text(1.5, 0.695, "chemical overlap\nremoved", fontsize=S.FS_TINY, color=TXC["chem"], ha="center", va="top", fontweight="bold", linespacing=1.25)
b.text(3.5, 0.695, "provenance\nremoved", fontsize=S.FS_TINY, color=TXC["prov"], ha="center", va="top", fontweight="bold", linespacing=1.25)


def chg(est, lo, hi):                       # change in rho = minus the (positive = worse) drop; 2 decimals, typographic minus
    f = lambda v: "0.00" if abs(v) < 0.005 else (f"{MN}{abs(v):.2f}" if v < 0 else f"+{v:.2f}")
    return f"{f(-est)} [{f(-hi)}, {f(-lo)}]"


b.text(-0.18, 0.13, f"random to whole\nexperiment\n\u0394 {chg(*DROPR[0, 2, :3])}", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center", linespacing=1.35)
b.plot([3.0, 3.0, 4.0, 4.0], [0.325, 0.345, 0.345, 0.325], color=S.MID, lw=S.LW_RULE, solid_capstyle="butt")
b.text(3.5, 0.36, f"no further step\n\u0394 {chg(*STEPR[0, :3])}", fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom", linespacing=1.35)
ov.text(2.88, R2 + HB_ + 0.38, "  ".join(f"{NUM[i]} {NAME[i]}" for i in range(NR)), fontsize=S.FS_SMALL, color=S.MID, ha="center", va="center")

# ================================================================== d: generality across experiments (all 69 lines drawn alike)
CX = 5.98
letter(CX - 0.17, R2 - 0.37, "d", "Per-experiment \u03c1")
c1 = axin(CX, R2, 1.17, HB_)
d = PEX[2, 0]                                   # XGBoost baseline, within-experiment Spearman rho: (rung, exp)
for e in range(d.shape[1]):
    c1.plot([0, 1], [d[0, e], d[3, e]], color=S.tint(S.MID, 0.55), lw=0.4, zorder=2)
c1.plot([0, 1], [L[2, 0, 0, 0], L[2, 0, 3, 0]], color=MC["mse"], lw=1.4, marker="o", ms=3.4, mec="white", mew=0.4, zorder=5)
c1.axhline(0.0, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
c1.set_xlim(-0.35, 1.35); c1.set_xticks([0, 1]); c1.set_xticklabels(["1\nrandom", "4\nwhole\nexperiment"], fontsize=S.FS_SMALL, linespacing=1.15)
c1.set_ylim(-0.7, 1.0); c1.set_yticks([-0.5, 0, 0.5, 1.0]); c1.set_ylabel("Spearman \u03c1")
c1.text(0.5, 1.03, f"n = {d.shape[1]} experiments; \u03c1 lower\nunder split 4 in {FDR}", fontsize=S.FS_TINY, color=S.MID, ha="center", va="bottom", transform=c1.transAxes, linespacing=1.3)

# ================================================================== e: the confound (axis starts at Tanimoto 1 and goes down)
R3 = R2 + HB_ + 0.86
HE = 1.80
letter(0.0, R3 - 0.37, "e", "The test set sits further from training as the split climbs")
BX = 0.58
dax = axin(BX, R3, 2.15, HE)


SV = []
for ri in range(NR - 1, -1, -1):
    m_, lo_, hi_ = ECDF[ri]; SV.append((ri, m_))
    dax.fill_between(XG, lo_, hi_, color=RC[ri], alpha=0.16, lw=0, zorder=1)
    dax.plot(XG, m_, color=RC[ri], lw=S.LW_LINE * 1.15, zorder=3 + (ri in (0,)), ls=("-" if ri in (0, 1, 3) else (0, (4, 1.2))))
dax.axvline(0.80, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=0.5)
dax.set_xlim(1.02, 0.25); dax.set_ylim(0, 1.0); dax.set_xlabel("Nearest training molecule\n(count-Tanimoto)"); dax.set_ylabel("Share of hits less similar than this")
dax.set_xticks([1.0, 0.9, 0.8, 0.7, 0.5, 0.3]); dax.set_yticks([0, 0.5, 1.0])
S80 = C["s80"][:, 0]; S1 = C["s1"][:, 0]
import matplotlib.patheffects as pe
YCH = 0.16                                                   # every curve is numbered on the same horizontal line, where it reaches this share
for ri, m_ in sorted(SV):
    j = int(np.argmax(m_ >= YCH)); xx = float(XG[j])
    dax.scatter([xx], [YCH], s=48, color=RC[ri], edgecolor="white", linewidth=0.7, zorder=6)
    dax.text(xx, YCH - 0.004, NUM[ri], fontsize=S.FS_TINY, color="white", fontweight="bold", ha="center", va="center", zorder=7)
# compact table inside the top-right of the axes: share of hits by rung
TW0, TW1, TW2, TRH, THH = 0.13, 0.385, 0.385, 0.125, 0.25
TXr = BX + 2.15 - 0.04 - (TW0 + TW1 + TW2); TYt = R3 + 0.05
ov.add_patch(Rectangle((TXr - 0.02, TYt - 0.03), TW0 + TW1 + TW2 + 0.04, 0.14 + THH + 5 * TRH + 0.04, fc="white", ec="none", alpha=0.92, zorder=7))
ov.text(TXr + (TW0 + TW1 + TW2) / 2, TYt + 0.045, f"Share of {int(C['n_hits']):,} hits with", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", fontweight="bold", zorder=9)
y0t = TYt + 0.11
ov.add_patch(Rectangle((TXr, y0t), TW0 + TW1 + TW2, THH, fc="#EDEDED", ec="none", zorder=8))
ov.text(TXr + TW0 + TW1 / 2, y0t + THH / 2, "Tanimoto\n\u2265 0.80", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", linespacing=1.2, zorder=9)
ov.text(TXr + TW0 + TW1 + TW2 / 2, y0t + THH / 2, "Tanimoto\n= 1", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", linespacing=1.2, zorder=9)
for ri in range(NR):
    yy = y0t + THH + ri * TRH
    if ri % 2 == 1: ov.add_patch(Rectangle((TXr, yy), TW0 + TW1 + TW2, TRH, fc="#F4F4F4", ec="none", zorder=8))
    ov.text(TXr + TW0 / 2, yy + TRH / 2, NUM[ri], fontsize=S.FS_TINY, color=TXC[GRP[ri]], fontweight="bold", ha="center", va="center", zorder=9)
    ov.text(TXr + TW0 + TW1 / 2, yy + TRH / 2, f"{S80[ri] * 100:.0f}%", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=9)
    ov.text(TXr + TW0 + TW1 + TW2 / 2, yy + TRH / 2, f"{S1[ri] * 100:.0f}%", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=9)
for yy in (y0t, y0t + THH, y0t + THH + 5 * TRH): ov.plot([TXr, TXr + TW0 + TW1 + TW2], [yy, yy], color=S.INK, lw=S.LW_RULE, zorder=9)

# ================================================================== f: published models (the panel that carries the argument)
EX = 3.42
letter(EX - 0.17, R3 - 0.37, "f", "Published models and the XGBoost baseline across the five splits")
PARTIAL_ = bool((PUBF[np.isfinite(PUBR[:, :, 0])] < 7).any())
e = axin(EX, R3, 3.73, HE); shade_groups(e)
e.axhline(0.0, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
_rx = [i + 2 for i, v in enumerate(EXCLR) if v]
RXTXT = f"95% CI excludes 0 at rung{'s' if len(_rx) > 1 else ''} " + (f"{_rx[0]} to {_rx[-1]}" if _rx == list(range(_rx[0], _rx[-1] + 1)) and len(_rx) > 1 else ", ".join(map(str, _rx))) + " for every model"
OFE = {"mse": -0.23, "pub_lion": 0.0, "pub_agile_mordred": 0.23}
for ai, a in enumerate(PUBARMS):
    ok = np.isfinite(PUBR[ai, :, 0]); xs = XT + OFE[a]
    OPEN = ok & (PUBF[ai] < 7) & (XT >= 3)                      # a provenance-rung cell with fewer than all 7 folds is not a result
    ln = ok & ~OPEN; e.plot(xs[ln], PUBR[ai, ln, 0], color=S.tint(MC[a], 0.45), lw=S.LW_LINE * 1.2, ls=(0, (3, 2)), zorder=2)
    for ri in range(NR):
        if not ok[ri]: continue
        S.interval(e, PUBR[ai, ri, 1], PUBR[ai, ri, 2], xs[ri], horizontal=False, color=S.tint(MC[a], 0.35), zorder=2.5)
        prov = bool(OPEN[ri])
        e.plot([xs[ri]], [PUBR[ai, ri, 0]], MK[a], mfc=("white" if prov else MC[a]), mec=MC[a], mew=0.8 if prov else 0.4, ms=4.4, zorder=3)
e.set_ylim(-0.17, 0.76); e.set_yticks([0, 0.2, 0.4]); e.set_xlim(-0.5, NR - 0.5); e.set_xticks(XT); e.set_ylabel("Within-experiment Spearman \u03c1")
NLAB = [(str(int(PUBN[:, i].min())) if PUBN[:, i].min() == PUBN[:, i].max() else f"{int(PUBN[:, i].min())}\u2013{int(PUBN[:, i].max())}") for i in range(NR)]
e.set_xticklabels([f"{NUM[i]}\n{NAME[i].replace(' ', chr(10))}\nn = {NLAB[i]}" + (f"\n{PUBF[0, i]}/7 folds" if PARTIAL_ else "") for i in range(NR)], fontsize=S.FS_SMALL, linespacing=1.2)
if PARTIAL_:
    e.text(0.02, 0.985, "PRELIMINARY", fontsize=S.FS + 0.5, color=CB["red"], ha="left", va="top", transform=e.transAxes, fontweight="bold")
    e.text(0.02, 0.925, "n and folds differ by rung", fontsize=S.FS_SMALL, color=CB["red"], ha="left", va="top", transform=e.transAxes)
    if (PUBF[:, 3:] < 7).any(): e.text(0.985, 0.985, "open markers:\nnot results", fontsize=S.FS_SMALL, color=CB["red"], ha="right", va="top", transform=e.transAxes, linespacing=1.3)
else:                                                          # final run: the drop to the last rung, per model, in the top band
    e.text(-0.42, 0.715, "\u0394\u03c1, rung 1 to 5:", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")
    for j, (a, xm) in enumerate(zip(PUBARMS, (1.62, 2.50, 3.38))):
        e.plot([xm], [0.715], MK[a], color=MC[a], ms=3.6, mec="white", mew=0.3, zorder=4, clip_on=False)
        e.text(xm + 0.1, 0.715, f"{MN}{DROPR[j, 3, 0]:.2f}", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")
    e.text(-0.42, 0.64, RXTXT, fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")
for j, a in enumerate(PUBARMS):
    xk = [-0.42, 1.30, 2.50][j]; yk = -0.105
    e.plot([xk], [yk], MK[a], color=MC[a], ms=4.0, mec="white", mew=0.3, zorder=4); e.text(xk + 0.12, yk, ML[a], fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center")

# ------------------------------------------------------------------ save
def save_flush(fig, stem, pad=0.07, dpi=400):
    from PIL import Image
    from matplotlib.transforms import Bbox
    tb = fig.get_tightbbox(fig.canvas.get_renderer()); t = 0.02
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
    gr = np.array(Image.open(buf).convert("L")); h_, w_ = gr.shape
    ys, xs = np.where(gr < 250)
    mL, mR, mT, mB = xs.min() / dpi, (w_ - 1 - xs.max()) / dpi, ys.min() / dpi, (h_ - 1 - ys.max()) / dpi
    bb = Bbox([[tb.x0 - t + mL - pad, tb.y0 - t + mB - pad], [tb.x1 + t - mR + pad, tb.y1 + t - mT + pad]])
    fig.savefig(f"{stem}.pdf", bbox_inches=bb); fig.savefig(f"{stem}.png", bbox_inches=bb, dpi=dpi)


OUT = os.path.join(FIG, "fig3_ladder")
if os.environ.get("PROTO"): fig.savefig(os.environ["PROTO"], dpi=220)
else: save_flush(fig, OUT); print("saved figures/fig3_ladder.pdf/.png")
