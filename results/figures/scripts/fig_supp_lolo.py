"""Supplementary figure: the earlier 5-fold and leave-one-out protocols, XGBoost baseline only (in vitro, three model seeds averaged per experiment).

a    within-experiment Spearman rho (primary) on ten protocols, from random rows to leave-one-laboratory-out
b, c hit percentile and capture, secondary
d    drop from the random protocol (random minus protocol, paired; positive = worse than random), rho, all 69 experiments and the 66 experiments with at least 20 rows

Every plotted number is read from generalization_analysis/results/supp_lolo_data.csv (written by code/supp_lolo_cache.py); the script asserts the blocks, arm,
protocols and n it uses. This figure supports a statement about the XGBoost baseline only. Nothing is typed in except layout.
Run: python3 -I figures/scripts/fig_supp_lolo.py
"""
import os, sys, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))
import numpy as np, pandas as pd
import paper_plot_style as S
from paper_plot_style import plt, CB

SRC = os.path.join(FIG, "supp_lolo_data.csv")
D = pd.read_csv(SRC)
assert D.columns.tolist() == ["block", "arm", "metric", "rung_or_step", "value", "lo95", "hi95", "n", "note"] and set(D.arm) == {"mse"}
PR = ["RAND5", "MOL5", "BUT60", "BUT70", "EHO4", "EXP5", "LOPO", "PUB5", "LAB5", "LOLO"]
LV = D[D.block == "LOLO levels"]; DR = D[D.block == "LOLO drop"]
LV20 = D[D.block == "LOLO, experiments >= 20 rows levels"]; DR20 = D[D.block == "LOLO, experiments >= 20 rows drop"]
assert set(LV.n) == {69} and set(DR.n) == {69} and set(LV20.n) == {66} and set(DR20.n) == {66}
assert set(LV.rung_or_step) == set(PR) and set(DR.rung_or_step) == set(PR[1:])
CHANCE = {"rho": 0.0, "hitpct": 0.50, "cap10": 0.10}                        # in vitro chance values (the cache's notes state them)
assert all(s_ in LV.note.iloc[0] for s_ in ("chance rho 0", "hit percentile .50", "capture .10"))


def get(df, metric, rung):
    r = df[(df.metric == metric) & (df.rung_or_step == rung)]; assert len(r) == 1, (metric, rung, len(r))
    r = r.iloc[0]; return float(r.value), float(r.lo95), float(r.hi95)


LAB0 = ["random\nrows", "exact\nmolecule", "Butina\n0.6", "Butina\n0.7", "experiment\n4-fold", "experiment\n5-fold", "leave one\npublication", "publication\n5-fold", "laboratory\n5-fold", "leave one\nlaboratory"]
LAB = [f"{i + 1}\n{t}" for i, t in enumerate(LAB0)]
GC = {"chem": CB["green"], "prov": CB["purple"]}
BLUE = CB["blue"]
MN = "−"
XS = np.arange(len(PR))


def sg(v, nd=2): return "0.00" if abs(v) < 0.005 else (f"+{v:.{nd}f}" if v > 0 else f"{MN}{abs(v):.{nd}f}")


W = S.W2; H = 6.45
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1], zorder=20); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)
TXC = {"none": "#4D4D4D", "chem": "#00785A", "prov": "#9A4C7C"}
GCC = {"none": "#4D4D4D", "chem": CB["green"], "prov": CB["purple"]}
GROUPS = [(-0.45, 0.45, "none", "no group\nremoved"), (0.55, 3.45, "chem", "chemical overlap removed"), (3.55, 9.45, "prov", "provenance removed")]


def axin(x, ytop, w, h, **k): return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **k)


def letter(x, y, t, title=None):
    ov.text(x, y, t, fontsize=S.FS_PANEL, fontweight="bold", color=S.INK, ha="left", va="top")
    if title: ov.text(x + 0.17, y + 0.012, title, fontsize=S.FS, color=S.INK, ha="left", va="top")


def pill(x, y, w, h, fc="white", ec="#D6D6D6"):
    from matplotlib.patches import FancyBboxPatch
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc, ec=ec, lw=0.6, zorder=1))


def shade(ax):
    ax.axvspan(0.5, 3.5, color=S.tint(CB["green"], 0.90), lw=0, zorder=0)
    ax.axvspan(3.5, 9.5, color=S.tint(CB["purple"], 0.90), lw=0, zorder=0)


def bars(ax, labels):
    tr = ax.get_xaxis_transform()
    for xa, xb, g, lab in GROUPS:
        ax.add_patch(plt.Rectangle((xa, 1.02), xb - xa, 0.03, transform=tr, fc=GCC[g], ec="none", clip_on=False, zorder=4))
        if labels: ax.text((xa + xb) / 2, 1.075, lab, transform=tr, fontsize=S.FS_TINY, color=TXC[g], ha="center", va="bottom", fontweight="bold", linespacing=1.15)


def panel(ax, df, metric, ylim=None, col=BLUE, filled=True, off=0.0, rungs=PR):
    v = [get(df, metric, r) for r in rungs]; xs = np.array([PR.index(r) for r in rungs]) + off
    ax.plot(xs, [t[0] for t in v], color=S.tint(col, 0.45), lw=S.LW_LINE * 1.15, ls=(0, (3, 2)), zorder=2)
    for x_, t in zip(xs, v): S.interval(ax, t[1], t[2], x_, horizontal=False, color=S.tint(col, 0.30), lw=S.LW_ERR + 0.1, zorder=2.5)
    ax.plot(xs, [t[0] for t in v], "o", mfc=(col if filled else "white"), mec=(col if not filled else "white"), mew=(1.0 if not filled else 0.5), ms=4.4, zorder=3)
    return v


def setx(ax, labels=True):
    ax.set_xticks(XS); ax.set_xlim(-0.55, len(PR) - 0.45)
    if labels: ax.set_xticklabels(LAB, fontsize=S.FS_SMALL, linespacing=1.15)
    else: ax.set_xticklabels([str(i + 1) for i in XS], fontsize=S.FS_SMALL)


# top pills
pill(0.0, 0.04, 2.25, 0.24); ov.plot([0.15], [0.16], "o", color=BLUE, ms=4.4, mec="white", mew=0.3, zorder=3); ov.text(0.27, 0.16, "XGBoost baseline, pooled MSE", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", zorder=3)
pill(W - 3.62, 0.04, 3.62, 0.24, fc="#F4F7FB"); ov.text(W - 1.81, 0.16, "in vitro \u00b7 69 experiments \u00b7 26 laboratories \u00b7 3 model seeds", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", zorder=3)

# ================================================================== a: rho levels (primary)
AX, AW, AH = 0.62, 6.35, 1.15
A0 = 0.95
letter(0.0, A0 - 0.60, "a", "Within-experiment Spearman \u03c1 across protocols")
a = axin(AX, A0, AW, AH); shade(a); a.axhline(CHANCE["rho"], color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
v = panel(a, LV, "rho"); a.set_ylim(-0.04, 0.58); a.set_ylabel("Spearman \u03c1"); setx(a); bars(a, True)
a.text(-0.5, 0.0, "chance", fontsize=S.FS_TINY, color=S.MID, ha="left", va="bottom")
for x_, t in zip(XS, v): a.text(x_, t[2] + 0.015, sg(t[0]), fontsize=S.FS_TINY, color=S.INK, ha="center", va="bottom")
tr = a.get_xaxis_transform()                                                  # what the provenance protocols hold out, as brackets under the tick labels
for xa, xb, lab in ((3.7, 5.3, "experiment"), (5.7, 7.3, "publication"), (7.7, 9.3, "laboratory")):
    a.plot([xa, xb], [-0.44, -0.44], transform=tr, color=TXC["prov"], lw=0.8, clip_on=False, solid_capstyle="butt")
    a.text((xa + xb) / 2, -0.48, lab, transform=tr, fontsize=S.FS_TINY, color=TXC["prov"], ha="center", va="top", clip_on=False)

# ================================================================== b, c: hit percentile and capture (secondary)
R2 = A0 + AH + 1.06; HB = 0.96
for x0, w0, met, ttl, let in ((AX, 3.05, "hitpct", "Hit percentile", "b"), (AX + 3.30, 3.05, "cap10", "Capture of hits in top 10%", "c")):
    letter(x0 - 0.62 if let == "b" else x0 - 0.30, R2 - 0.34, let, ttl)
    ax = axin(x0, R2, w0, HB); shade(ax); ax.axhline(CHANCE[met], color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
    v = panel(ax, LV, met); lo_, hi_ = min(t[1] for t in v), max(t[2] for t in v); pad = 0.08 * (hi_ - min(lo_, CHANCE[met]))
    ax.set_ylim(min(lo_, CHANCE[met]) - pad, hi_ + pad); setx(ax, labels=False); bars(ax, False)
    ax.text(9.45, CHANCE[met], "chance", fontsize=S.FS_TINY, color=S.MID, ha="right", va="bottom")

# ================================================================== d: drop from the random protocol (rho)
R3 = R2 + HB + 0.72; HD = 1.05
letter(0.0, R3 - 0.34, "d", "Drop from the random protocol, \u03c1 (positive = worse)")
d = axin(AX, R3, AW, HD); shade(d); d.axhline(0, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
v1 = panel(d, DR, "rho", rungs=PR[1:], off=-0.12); v2 = panel(d, DR20, "rho", rungs=PR[1:], filled=False, off=0.12)
d.set_ylim(-0.08, max(t[2] for t in v1 + v2) + 0.04); d.set_ylabel("Random minus protocol, \u03c1"); setx(d); bars(d, False)
yk = d.get_ylim()[1] - 0.05
d.plot([0.35], [yk], "o", mfc=BLUE, mec="white", mew=0.5, ms=4.4); d.text(0.52, yk, "all 69 experiments", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center")
d.plot([2.15], [yk], "o", mfc="white", mec=BLUE, mew=1.0, ms=4.4); d.text(2.32, yk, "66 experiments with at least 20 rows", fontsize=S.FS_TINY, color=S.INK, ha="left", va="center")
t = v1[-1]; pill(5.30, R3 - 0.36, 1.67, 0.24, fc="#F4F7FB")
ov.text(6.135, R3 - 0.24, f"leave one laboratory out  {sg(t[0])} [{sg(t[1])}, {sg(t[2])}]", fontsize=S.FS_TINY, color=S.INK, ha="center", va="center", zorder=3)
ov.text(0.0, R3 + HD + 0.58, "Points: macro means over experiments, each experiment weighted 1; rules: 95% bootstrap over laboratories. XGBoost baseline only: this figure makes no claim about other models.", fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")

OUT = os.path.join(FIG, "fig_supp_lolo")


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


if os.environ.get("PROTO"): fig.savefig(os.environ["PROTO"], dpi=220)
else: save_flush(fig, OUT); print("saved figures/fig_supp_lolo.pdf/.png")
