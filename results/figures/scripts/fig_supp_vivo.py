"""Supplementary figure: the generalization ladder in vivo (XGBoost baseline, LiON, AGILE + Mordred).

a-c  levels on the four in vivo rungs (random rows, exact molecule, Butina 0.7, whole experiment) for within-experiment Spearman rho (primary), hit percentile and capture;
     the baseline alone has a leave-one-laboratory-out point (LiON and AGILE were not run there), drawn at a separate position and labelled baseline only

Every plotted number is read from generalization_analysis/results/supp_vivo_data.csv (written by code/supp_vivo_cache.py); the script asserts the blocks,
arms, rungs and n it uses. Chance lines are the in vivo values from the block "in vivo chance level". Nothing is typed in except layout.
Run: python3 -I figures/scripts/fig_supp_vivo.py
"""
import os, sys, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))
import numpy as np, pandas as pd
import paper_plot_style as S
from paper_plot_style import plt, CB

SRC = os.path.join(FIG, "supp_vivo_data.csv")
D = pd.read_csv(SRC)
assert D.columns.tolist() == ["block", "arm", "metric", "rung_or_step", "value", "lo95", "hi95", "n", "note"]
ARMS = ["mse", "pub_lion", "pub_agile_mordred"]; RUNGS = ["RAND7", "MOL7", "BUT70_7", "EXP7"]
LV = D[D.block == "in vivo levels"]; DR = D[D.block == "in vivo drop"]; PD = D[D.block == "in vivo paired rung difference"]; CH = D[D.block == "in vivo chance level"]
assert set(LV.arm) == set(ARMS) and set(LV.n) == {49} and set(DR.n) == {49} and set(PD.n) == {49}
CHANCE = {m: float(CH[CH.metric == m].value.iloc[0]) for m in ("rho", "hitpct", "cap10")}
assert CHANCE["rho"] == 0 and abs(CHANCE["hitpct"] - 0.519) < 5e-4 and abs(CHANCE["cap10"] - 0.116) < 5e-4


def get(df, arm, metric, rung):
    r = df[(df.arm == arm) & (df.metric == metric) & (df.rung_or_step == rung)]; assert len(r) == 1, (arm, metric, rung, len(r))
    r = r.iloc[0]; return float(r.value), float(r.lo95), float(r.hi95)


NAME = ["random", "exact\nmolecule", "Butina\n0.7", "whole\nexperiment"]
NUM = ["1", "2", "3", "4"]
GC = {"none": "#4D4D4D", "chem": CB["green"], "prov": CB["purple"]}
MC = {"mse": CB["blue"], "pub_lion": S.INK, "pub_agile_mordred": CB["sky"]}
MK = {"mse": "o", "pub_lion": "s", "pub_agile_mordred": "^"}
ML = {"mse": "XGBoost baseline", "pub_lion": "LiON", "pub_agile_mordred": "AGILE + Mordred"}
OFF = {"mse": -0.23, "pub_lion": 0.0, "pub_agile_mordred": 0.23}
XLOLO = 4.55
MN = "−"


def sg(v, nd=2): return "0.00" if abs(v) < 0.005 else (f"+{v:.{nd}f}" if v > 0 else f"{MN}{abs(v):.{nd}f}")


W = S.W2; H = 3.95
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1], zorder=20); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)


def axin(x, ytop, w, h, **k): return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **k)


def letter(x, y, t, title=None):
    ov.text(x, y, t, fontsize=S.FS_PANEL, fontweight="bold", color=S.INK, ha="left", va="top")
    if title: ov.text(x + 0.17, y + 0.012, title, fontsize=S.FS, color=S.INK, ha="left", va="top")


def shade(ax, lolo=True):
    ax.axvspan(0.5, 2.5, color=S.tint(GC["chem"], 0.90), lw=0, zorder=0)
    ax.axvspan(2.5, 3.5, color=S.tint(GC["prov"], 0.90), lw=0, zorder=0)
    if lolo: ax.axvspan(XLOLO - 0.5, XLOLO + 0.5, color="#F1F1F1", lw=0, zorder=0); ax.axvline(3.95, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=0.5)


def xt(ax, names=True):
    ax.set_xticks([0, 1, 2, 3, XLOLO]); ax.set_xlim(-0.5, XLOLO + 0.6)
    if names: ax.set_xticklabels([f"{NUM[i]}\n{NAME[i]}" for i in range(4)] + ["LOLO\nbaseline\nonly"], fontsize=S.FS_SMALL, linespacing=1.15)
    else: ax.set_xticklabels(NUM + ["LOLO"], fontsize=S.FS_SMALL)


# ================================================================== a-c: levels
TOP, HT = 1.02, 2.28
PAN = [(0.62, 2.28, "rho", "Within-experiment Spearman \u03c1", "a"), (3.45, 1.75, "hitpct", "Hit percentile", "b"), (5.65, 1.52, "cap10", "Capture, top 10%", "c")]
TXC = {"chem": "#00785A", "prov": "#9A4C7C"}
HDR = [(0.5, 2.5, "chem", "chemical overlap\nremoved"), (2.5, 3.5, "prov", "provenance\nremoved")]


def pill(x, y, w, h, fc="white", ec="#D6D6D6"):
    from matplotlib.patches import FancyBboxPatch
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc, ec=ec, lw=0.6, zorder=1))


# legend and corpus pills along the top
LX = 0.0
for a in ARMS:
    w = 0.40 + 0.052 * len(ML[a]); pill(LX, 0.04, w, 0.24)
    ov.plot([LX + 0.15], [0.16], MK[a], color=MC[a], ms=4.4, mec="white", mew=0.3, zorder=3); ov.text(LX + 0.27, 0.16, ML[a], fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", zorder=3)
    LX += w + 0.10
pill(W - 2.62, 0.04, 2.62, 0.24, fc="#F4F7FB"); ov.text(W - 1.31, 0.16, "in vivo \u00b7 49 experiments \u00b7 25 laboratories", fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", zorder=3)
for x0, w0, met, ttl, let in PAN:
    ax = axin(x0, TOP, w0, HT); shade(ax)
    ch = CHANCE[met]; ax.axhline(ch, color=S.LIGHT, lw=S.LW_RULE, ls=(0, (1, 2)), zorder=1)
    lo_, hi_ = LV[LV.metric == met].lo95.min(), LV[LV.metric == met].hi95.max(); pad = 0.05 * (hi_ - min(lo_, ch))
    ax.set_ylim(min(lo_, ch) - pad, hi_ + pad)
    for a in ARMS:
        v = [get(LV, a, met, r) for r in RUNGS]; xs = np.arange(4) + OFF[a]
        ax.plot(xs, [t[0] for t in v], color=S.tint(MC[a], 0.45), lw=S.LW_LINE * 1.15, ls=(0, (3, 2)), zorder=2)
        for x_, t in zip(xs, v): S.interval(ax, t[1], t[2], x_, horizontal=False, color=S.tint(MC[a], 0.30), lw=S.LW_ERR + 0.1, zorder=2.5)
        ax.plot(xs, [t[0] for t in v], MK[a], color=MC[a], ms=4.4, mec="white", mew=0.5, zorder=3)
    t = get(LV, "mse", met, "LOLO"); S.interval(ax, t[1], t[2], XLOLO, horizontal=False, color=S.tint(MC["mse"], 0.30), lw=S.LW_ERR + 0.1, zorder=2.5)
    ax.plot([XLOLO], [t[0]], MK["mse"], color=MC["mse"], ms=4.4, mec="white", mew=0.5, zorder=3)
    xt(ax, names=(let == "a"))
    ax.text(-0.45, ch, "chance", fontsize=S.FS_TINY, color=S.MID, ha="left", va="bottom")
    letter(x0 - (0.52 if let == "a" else 0.30), TOP - 0.64, let, ttl)
    tr = ax.get_xaxis_transform()
    for xa, xb, g, lab in HDR:                                                       # group bars above the axes, same hues as the main ladder
        ax.add_patch(plt.Rectangle((xa + 0.04, 1.02), xb - xa - 0.08, 0.03, transform=tr, fc=GC[g], ec="none", clip_on=False, zorder=4))
        if let == "a": ax.text((xa + xb) / 2, 1.07, lab, transform=tr, fontsize=S.FS_TINY, color=TXC[g], ha="center", va="bottom", fontweight="bold", linespacing=1.15)
    ax.add_patch(plt.Rectangle((XLOLO - 0.5, 1.02), 1.0, 0.03, transform=tr, fc=S.MID, ec="none", clip_on=False, zorder=4))
    if let == "a": ax.text(XLOLO, 1.07, "baseline\nonly", transform=tr, fontsize=S.FS_TINY, color=S.MID, ha="center", va="bottom", fontweight="bold", linespacing=1.15)
    ax.plot([3.88, 4.02], [-0.02, 0.02], transform=ax.transAxes if False else tr, color=S.INK, lw=0) if False else None
    if let == "a": ax.set_ylabel("Spearman \u03c1")
ov.text(0.62, TOP + HT + 0.64, "Points: macro means over experiments; rules: 95% bootstrap over laboratories. Dotted lines: in vivo chance values (small experiments put hit percentile and capture slightly above 0.50 and 0.10).", fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")

OUT = os.path.join(FIG, "fig_supp_vivo")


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
else: save_flush(fig, OUT); print("saved figures/fig_supp_vivo.pdf/.png")
