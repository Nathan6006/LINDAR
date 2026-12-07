"""Part 3 design-rules figure (v4 styling): a schematic and the morpholine forest stacked on the left, the descriptor matrix on the right.

a  analysis design: lipids of one experiment and recipe -> three nested comparison sets (pooled, size-adjusted, within series), each shown with one
   example pair and a shrinking association bar (a drawing, not data)
b  dimethylamino -> morpholine head swap: one point per laboratory above, the three pooled estimates as distributions (normal curve from the estimate and its 95% interval) below
c  heat matrix: descriptors x (pooled, size-adjusted, within chemical family at Butina 0.6 and 0.7); colour = Spearman rho, dark outline = the 95%
   interval (size-adjusted: p < 0.05) excludes 0, hatched = not computed / not applicable

Every plotted number is read from fig4_design_rules_cache.json, which fig4_design_rules_cache.py parses (and asserts) from
results/06_structure_activity/outputs/part3_numbers.csv.
Run: python3 -I figures/scripts/fig4_design_rules_cache.py ; python3 -I figures/scripts/fig4_design_rules.py
"""
import os, sys, io, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))
import numpy as np
import paper_plot_style as S
from paper_plot_style import plt, CB
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

J = json.load(open(os.path.join(FIG, "cache", "fig4_design_rules_cache.json")))
DESC, LABS, POOL, ZHA, CEN = J["descriptors"], J["labs"], J["pooled"], J["zha"], J["census"]
MN = "−"


def sg(v, nd=2):
    if nd == 2 and abs(v) < 0.005: return "0.00"
    return f"+{v:.{nd}f}" if v >= 0 else f"{MN}{abs(v):.{nd}f}"


def pfmt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


W = S.W2; H = 6.40
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1], zorder=20); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)


def axin(x, ytop, w, h, **k): return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **k)


def letter(x, y, t, title=None):
    ov.text(x, y, t, fontsize=S.FS_PANEL, fontweight="bold", color=S.INK, ha="left", va="top")
    if title: ov.text(x + 0.17, y + 0.012, title, fontsize=S.FS, color=S.INK, ha="left", va="top")


def card(x, y, w, h, fc, r=0.05, **k):
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none", **k))


BLUE, RED, ORG, GRN = CB["blue"], CB["red"], CB["orange"], CB["green"]
SERC = [BLUE, ORG, GRN]
STAGE_FC = ["#EEF4FA", "#DCE9F5", "#C6DBEE"]                                 # progressively narrower comparison sets
STAGE_BAR = [S.tint(BLUE, 0.55), S.tint(BLUE, 0.25), BLUE]


def glyph(x, y, color, size, sc=1.0, lw=1.0):
    """lipid: a head and two tails; tail length = size (0..1)"""
    ov.add_patch(plt.Circle((x, y), 0.034 * sc, fc=color, ec="white", lw=0.5, zorder=6))
    L = (0.05 + 0.11 * size) * sc
    for dx in (-0.016 * sc, 0.016 * sc): ov.plot([x + dx, x + dx + 0.004], [y + 0.03 * sc, y + 0.03 * sc + L], color=color, lw=lw * 1.2, solid_capstyle="round", zorder=5)


# ================================================================== a: analysis design (schematic)
letter(0.0, 0.0, "a", "Analysis design")
# top band: corpus -> block -> rank correlation
TBY, TBH, TBW = 0.32, 0.70, 0.90
TBX = (0.0, 1.025, 2.05)
for x0, ttl in zip(TBX, ("corpus", "block", "rank correlation")):
    card(x0, TBY, TBW, TBH, "#F4F4F4")
    ov.text(x0 + TBW / 2, TBY + 0.09, ttl, fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", fontweight="bold")
CYM = TBY + 0.46                                                                      # vertical centre of the drawings
for k in range(2):
    ov.annotate("", xy=(TBX[k + 1] - 0.005, CYM), xytext=(TBX[k] + TBW + 0.005, CYM), arrowprops=dict(arrowstyle="-|>", color=S.MID, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
# corpus: three laboratories as clusters of lipids
rs = np.random.RandomState(7)
for li, (cx, cy) in enumerate(((0.24, 0.0), (0.50, -0.07), (0.72, 0.02))):
    ov.add_patch(plt.Circle((cx, CYM + cy), 0.12, fc=S.tint(SERC[li], 0.80), ec="none", zorder=2))
    for q in range(5):
        glyph(cx + rs.uniform(-0.07, 0.07), CYM + cy + rs.uniform(-0.07, 0.0), SERC[li], rs.rand(), sc=0.45, lw=0.7)
# block: one experiment and one recipe
bx = TBX[1]
ov.add_patch(FancyBboxPatch((bx + 0.10, CYM - 0.20), TBW - 0.20, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=S.MID, lw=0.7, ls=(0, (3, 2)), zorder=2))
for q in range(5): glyph(bx + 0.20 + q * 0.125, CYM - 0.07, BLUE, [0.2, 0.7, 0.45, 0.9, 0.3][q], sc=0.62, lw=0.8)
# rank correlation: descriptor against activity inside the block
sx = TBX[2]
ov.plot([sx + 0.18, sx + 0.18], [CYM - 0.20, CYM + 0.18], color=S.MID, lw=0.6, zorder=2); ov.plot([sx + 0.18, sx + 0.76], [CYM + 0.18, CYM + 0.18], color=S.MID, lw=0.6, zorder=2)
px = np.array([0.0, 0.12, 0.2, 0.31, 0.38, 0.45, 0.55]); py = np.array([0.50, 0.33, 0.40, 0.27, 0.15, 0.20, 0.07])
ov.scatter(sx + 0.22 + px * 0.9, CYM + 0.10 - py * 0.62, s=3.2, color=BLUE, zorder=4, lw=0)
ov.plot([sx + 0.22, sx + 0.70], [CYM + 0.10 - 0.50 * 0.62 + 0.04, CYM + 0.10 - 0.05 * 0.62 - 0.04][::-1], color=BLUE, lw=0.8, ls=(0, (3, 1.5)), zorder=3)
ov.annotate("", xy=(1.475, TBY + TBH + 0.22), xytext=(1.475, TBY + TBH + 0.02), arrowprops=dict(arrowstyle="-|>", color=S.MID, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
# the three comparison sets
STAGES = [("Pooled", (0.2, BLUE), (0.9, ORG), 0.44, False),
          ("Size-adjusted", (0.55, BLUE), (0.55, ORG), 0.27, False),
          ("Within series", (0.55, BLUE), (0.55, BLUE), 0.12, True)]
SH = 0.44; SY = [TBY + TBH + 0.26 + r * (SH + 0.08) for r in range(3)]
for r, (nm, (sa, ca), (sb, cb_), bw, same) in enumerate(STAGES):
    y = SY[r]
    card(0.0, y, 2.95, SH, STAGE_FC[r], r=0.06)
    ov.add_patch(plt.Circle((0.18, y + SH / 2), 0.10, fc=STAGE_BAR[r], ec="white", lw=0.8, zorder=3))
    ov.text(0.18, y + SH / 2, str(r + 1), fontsize=S.FS_SMALL, color="white" if r else S.INK, ha="center", va="center", fontweight="bold", zorder=4)
    ov.text(0.36, y + SH / 2, nm, fontsize=S.FS, color=S.INK, ha="left", va="center", fontweight="bold")
    gx0, gx1 = 1.72, 2.16
    glyph(gx0, y + 0.12, ca, sa, sc=0.9); glyph(gx1, y + 0.12, cb_, sb, sc=0.9)
    ov.annotate("", xy=(gx1 - 0.07, y + 0.12), xytext=(gx0 + 0.07, y + 0.12), arrowprops=dict(arrowstyle="<->", color=(BLUE if same else S.MID), lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=5, ls="-" if r else (0, (2, 1.5))), zorder=4)
    ov.add_patch(Rectangle((2.45, y + SH / 2 - 0.065), bw, 0.13, fc=STAGE_BAR[r] if r else BLUE, ec="none", zorder=3))
    if r < 2: ov.annotate("", xy=(1.475, SY[r + 1] - 0.015), xytext=(1.475, y + SH + 0.015), arrowprops=dict(arrowstyle="-|>", color=S.MID, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=6))
ov.text(2.67, SY[0] + 0.075, "association", fontsize=S.FS_TINY, color=S.MID, ha="center", va="center")
A_END = SY[2] + SH

# ================================================================== b: morpholine head swap, laboratories and pooled distribution
BY = A_END + 0.26
letter(0.0, BY, "b", "Dimethylamino to morpholine head swap")
FX, FW = 0.80, 1.16
XL_, XR_ = -1.12, 0.32
labs = sorted(LABS, key=lambda l: l["est"])
HB, HH = BY + 0.32, 0.24                                                            # header band: top and height
TY, TH = HB + HH + 0.04, 0.94
RX = FX + FW + 0.08
TC = [RX - 0.02, RX + 0.50]                                                         # left edges of the scaffolds and experiments columns
TW = 1.00
TX0, TX1 = 0.0, RX - 0.05 + TW                                                      # the table spans the laboratory names, the points and the two count columns
card(TX0, HB, TX1 - TX0, HH, "#E6EDF5", r=0.03)
ov.text(0.04, HB + HH / 2, "Laboratory", fontsize=S.FS_TINY - 0.2, color=S.INK, ha="left", va="center", fontweight="bold")
ov.text(FX + FW / 2, HB + HH / 2, "Estimate (z)", fontsize=S.FS_TINY - 0.2, color=S.INK, ha="center", va="center", fontweight="bold")
ov.text(TC[0] + 0.18, HB + HH / 2, "Scaffolds", fontsize=S.FS_TINY - 0.2, color=S.INK, ha="center", va="center", fontweight="bold")
ov.text(TC[1] + 0.18, HB + HH / 2, "Experiments", fontsize=S.FS_TINY - 0.2, color=S.INK, ha="center", va="center", fontweight="bold")
tx = axin(FX, TY, FW, TH)
tx.set_xlim(XL_, XR_); tx.set_ylim(len(labs) - 0.35, -0.65)
tx.axvline(0, color=S.LIGHT, lw=S.LW_RULE, zorder=1)
tx.axvspan(XL_, 0, color="#F1F6FB", lw=0, zorder=0)
for k, l in enumerate(labs):
    tx.plot([XL_, l["est"]], [k, k], color="#DDE7F1", lw=0.5, zorder=1)
    tx.plot([l["est"]], [k], "o", ms=2.4 + 0.8 * np.sqrt(l["scaffolds"] / 10), color=BLUE, mec="white", mew=0.5, zorder=3)
tx.set_yticks([]); tx.set_xticks([]); tx.spines["left"].set_visible(False); tx.spines["bottom"].set_visible(False)
ty_ = lambda k: TY + (k + 0.65) / (len(labs) - 0.35 + 0.65) * TH
rh_ = TH / (len(labs) - 0.35 + 0.65)
for k, l in enumerate(labs):
    if k % 2 == 0:                                                              # row banding drawn around the points axes so it never covers a point
        ov.add_patch(Rectangle((TX0, ty_(k) - rh_ / 2), FX - TX0, rh_, fc="#F4F7FB", ec="none", zorder=0))
        ov.add_patch(Rectangle((FX + FW, ty_(k) - rh_ / 2), TX1 - FX - FW, rh_, fc="#F4F7FB", ec="none", zorder=0))
        tx.axhspan(k - 0.5, k + 0.5, xmin=0, xmax=1, color="#E8F0F8", lw=0, zorder=0.2)
    ov.text(FX - 0.07, ty_(k), l["lab"], fontsize=S.FS_SMALL, color=S.INK, ha="right", va="center")
    ov.text(TC[0] + 0.18, ty_(k), f"{l['scaffolds']}", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center")
    ov.text(TC[1] + 0.18, ty_(k), f"{l['exps']}", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center")
ov.plot([TX0, TX1], [TY + TH + 0.02, TY + TH + 0.02], color=S.INK, lw=S.LW_RULE)
# pooled estimate as a distribution (normal curve from the estimate and its 95% interval), a total row of the same table
DY, DH = TY + TH + 0.06, 0.68
dx = axin(FX, DY, FW, DH)
dx.set_xlim(XL_, XR_); xs = np.linspace(XL_, XR_, 400)
p = POOL["all"]; sd = (p["hi"] - p["lo"]) / (2 * 1.96)
y = np.exp(-0.5 * ((xs - p["est"]) / sd) ** 2)
dx.set_ylim(-0.42, 1.12)
dx.axvline(0, color=S.LIGHT, lw=S.LW_RULE, zorder=1)
dx.fill_between(xs, 0, y, color=S.tint(BLUE, 0.55), lw=0, zorder=2)
dx.fill_between(xs, 0, np.where((xs >= p["lo"]) & (xs <= p["hi"]), y, 0), color=S.tint(BLUE, 0.15), lw=0, zorder=2.5)
dx.plot(xs, y, color=BLUE, lw=0.9, zorder=3)
dx.plot([p["est"], p["est"]], [0, 1], color=BLUE, lw=0.6, ls=(0, (2, 1.5)), zorder=3)
dx.plot([p["lo"], p["hi"]], [-0.22, -0.22], color=BLUE, lw=S.LW_ERR + 0.3, solid_capstyle="butt", zorder=5)
dx.plot([p["est"]], [-0.22], "D", ms=4.2, color=BLUE, mec="white", mew=0.5, zorder=6)
dx.set_yticks([])
dx.spines["left"].set_visible(False)
dx.set_xticks([-1.0, -0.5, 0.0]); dx.set_xticklabels([f"{MN}1.0", f"{MN}0.5", "0"], fontsize=S.FS_SMALL)
dx.tick_params(axis="x", length=2, pad=1)
dyy = lambda yv: DY + (1.12 - yv) / (1.12 + 0.42) * DH
ov.text(FX - 0.07, dyy(0.62), "Pooled", fontsize=S.FS_SMALL, color=S.INK, ha="right", va="center", fontweight="bold")
ov.text(FX - 0.07, dyy(0.62) + 0.115, f"I² {p['i2']:.2f}", fontsize=S.FS_TINY, color="#9A9A9A", ha="right", va="center")
ov.text(TC[0] + 0.18, dyy(0.62), f"{p['scaffolds']}", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", fontweight="bold")
ov.text(TC[1] + 0.18, dyy(0.62), f"{p['exps']}", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", fontweight="bold")
B_END = DY + DH + 0.22

# ================================================================== c: heat matrix
CX0 = 3.03
letter(CX0 - 0.08, 0.0, "c", "Descriptor–activity association")
LBL = 1.00
CW, CG = 0.74, 0.045
GX = [CX0 + LBL + k * (CW + CG) for k in range(4)]
HY = 0.28
RH = 0.30; Y0 = HY + 0.50
CM = LinearSegmentedColormap.from_list("rr", ["#2F6DA8", "#8FB8DA", "#F6F3F1", "#EFA98A", "#BD4B45"])
VM = 0.30
col = lambda v: CM((np.clip(v, -VM, VM) + VM) / (2 * VM))
# column group headers: a coloured bar for each comparison set, in the same blues as panel a
HEADS = [(GX[0], CW, "raw pooled", STAGE_BAR[0]), (GX[1], CW, "size-adjusted", STAGE_BAR[1]), (GX[2], 2 * CW + CG, "within chemical family", STAGE_BAR[2])]
for x0, w0, t1, c in HEADS:
    ov.add_patch(Rectangle((x0, HY + 0.02), w0, 0.04, fc=c, ec="none"))
    ov.text(x0 + w0 / 2, HY + 0.17, t1, fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", fontweight="bold")
for k, cut in ((2, "0.6"), (3, "0.7")): ov.text(GX[k] + CW / 2, HY + 0.32, f"Butina {cut}", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center")
for xa in (GX[0] + CW + 0.002, GX[1] + CW + 0.002):
    ov.text(xa + CG / 2, HY + 0.04, "›", fontsize=S.FS, color=S.MID, ha="center", va="center")
HATCH = dict(fc="#F8F8F8", ec="#DDDDDD", lw=0.3, hatch="////")


def cell(x0, y, v, line1, sig):
    ov.add_patch(FancyBboxPatch((x0, y), CW, RH - 0.03, boxstyle="round,pad=0,rounding_size=0.03", fc=col(v), ec="none", zorder=2))
    if sig: ov.add_patch(FancyBboxPatch((x0, y), CW, RH - 0.03, boxstyle="round,pad=0,rounding_size=0.03", fc="none", ec=S.INK, lw=1.0, zorder=5))
    ov.text(x0 + CW / 2, y + 0.086, sg(v), fontsize=S.FS, color=S.INK, ha="center", va="center", zorder=6, fontweight="bold" if sig else "normal")
    ov.text(x0 + CW / 2, y + 0.192, line1, fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=6)


def blank(x0, y, txt):
    ov.add_patch(FancyBboxPatch((x0, y), CW, RH - 0.03, boxstyle="round,pad=0,rounding_size=0.03", zorder=1, **HATCH))
    ov.text(x0 + CW / 2, y + (RH - 0.03) / 2, txt, fontsize=S.FS_TINY, color="#9A9A9A", ha="center", va="center", zorder=3, linespacing=1.15, style="italic")


for i, d in enumerate(DESC):
    y = Y0 + i * RH
    ov.text(GX[0] - 0.09, y + 0.086, d["name"], fontsize=S.FS_SMALL, color=S.INK, ha="right", va="center", fontweight="bold" if d.get("size_itself") else "normal")
    thin = d["labs"] < 8
    ov.text(GX[0] - 0.09, y + 0.192, f"I² {d['i2']:.2f}" + (f"  ·  only {d['labs']} labs" if thin else ""), fontsize=S.FS_TINY, color="#9A9A9A", ha="right", va="center")
    est, lo, hi = d["pooled"]
    cell(GX[0], y, est, f"{d['pos']} up / {d['neg']} down", lo > 0 or hi < 0)
    if d.get("size_itself"): blank(GX[1], y, "n/a")
    else: cell(GX[1], y, d["adj"], pfmt(d["adj_p"]), d["adj_p"] < 0.05)
    for k, cut in ((2, "0.6"), (3, "0.7")):
        if cut in d["series"]:
            s_ = d["series"][cut]; cell(GX[k], y, s_["est"], f"{s_['pos']} up / {s_['neg']} down", s_["lo"] > 0 or s_["hi"] < 0)
        else: blank(GX[k], y, "n/a")
ysep = Y0 + 1 * RH - 0.015
ov.plot([CX0 + 0.05, GX[3] + CW], [ysep, ysep], color="#CFCFCF", lw=0.5, ls=(0, (2, 2)), zorder=1)
# colour bar
CBY = Y0 + len(DESC) * RH + 0.07
cb = axin(GX[0], CBY, GX[3] + CW - GX[0], 0.11)
cb.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CM, extent=[-VM, VM, 0, 1]); cb.set_yticks([]); cb.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
cb.set_xticklabels([MN + "0.3", MN + "0.2", MN + "0.1", "0", "0.1", "0.2", "0.3"], fontsize=S.FS_TINY); cb.tick_params(length=2, pad=1)
for sp in cb.spines.values(): sp.set_visible(False)
ov.text(GX[0], CBY + 0.27, "Dark outline: 95% interval excludes 0 (p < 0.05 for size-adjusted).", fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")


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


OUT = os.path.join(FIG, "fig4_design_rules")
if os.environ.get("PROTO"): fig.savefig(os.environ["PROTO"], dpi=220)
else: save_flush(fig, OUT); print("saved figures/fig4_design_rules.pdf/.png")
