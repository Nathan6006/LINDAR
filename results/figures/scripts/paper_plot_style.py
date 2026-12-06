"""Shared figure style for the paper figures. Import, do not re-declare.

PRESET "publication", built against the Nature research figure guide
(research-figure-guide.nature.com, "preparing figures: our specifications" and
"building and exporting figure panels"):

  * ONE sans-serif family across every figure of a paper, Helvetica or Arial;
  * text 5 pt minimum, 7 pt maximum AT FINAL PRINTED SIZE, so a figure is drawn at the
    size it prints and never drawn large and shrunk (shrinking is what eats hairlines);
  * line and stroke weights 0.25-1 pt at final size;
  * single column 89 mm = 3.50 in, double column 183 mm = 7.20 in, height <= 170 mm;
  * panel letters bold lower case, set outside the axes, not inside the data area.

Intervals follow Cumming, Fidler & Vaux, J Cell Biol 177:7 (2007): draw the interval as
a THIN NEUTRAL RULE under the point estimate, never as a coloured slab with the visual
weight of the data, and say in the figure's own footnote what kind of interval it is.
Helper `interval()` below is the only sanctioned way to draw one in this figure set.

Colours stay Okabe-Ito (colour-blind safe; FIGURE_CONVENTIONS flags tab10 as not).
`tint()` lightens a hue for large filled areas so a bar is a background for its label
rather than a block of saturated ink.

Nothing in this module reads or writes data. Style only.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

# ---- type scale (pt at final size) and stroke weights (pt) ----
FONT_SIZE = 7          # body text in a figure
FS = FONT_SIZE
FS_TICK = 6.5          # tick labels
FS_SMALL = 6.0         # value labels, in-panel annotation
FS_TINY = 5.5          # footnote under the panel
FS_PANEL = 8.0         # bold panel letter
FS_TITLE = 7.5         # in-figure headline, regular weight
LW_AXIS = 0.5          # spines, ticks
LW_LINE = 0.9          # data lines
LW_RULE = 0.6          # reference lines (zero, chance, median)
LW_ERR = 0.7           # interval rules
MS = 3.2               # marker size (points)
DPI = 300

# ---- canvas widths (inches) ----
W1 = 3.50              # 89 mm, single column
W15 = 5.50             # 140 mm
W2 = 7.20              # 183 mm, double column
HMAX = 6.69            # 170 mm

# ---- neutrals ----
INK = "#111111"
MID = "#737373"
LIGHT = "#A6A6A6"
FAINT = "#E8E8E8"

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_TICK,
    'figure.dpi': DPI, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.grid': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': LW_AXIS, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'axes.titlelocation': 'left', 'axes.titlepad': 4.0,
    'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.width': LW_AXIS, 'ytick.major.width': LW_AXIS,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.width': LW_AXIS, 'ytick.minor.width': LW_AXIS,
    'xtick.minor.size': 1.4, 'ytick.minor.size': 1.4,
    'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0,
    'lines.linewidth': LW_LINE, 'lines.markersize': MS, 'lines.markeredgewidth': 0.0,
    'lines.solid_capstyle': 'round',
    'patch.linewidth': LW_AXIS, 'patch.edgecolor': 'none', 'hatch.linewidth': 0.4,
    'errorbar.capsize': 0,
    'legend.frameon': False, 'legend.handlelength': 1.1, 'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.1, 'legend.borderpad': 0.0, 'legend.labelspacing': 0.35,
    'legend.borderaxespad': 0.3,
    'text.usetex': False, 'mathtext.fontset': 'dejavusans',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})

# colour-blind-safe (Okabe-Ito); `grey`/`black` are the figure neutrals
CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": MID, "black": INK}
OKABE = dict(black="#000000", orange=CB["orange"], sky=CB["sky"], green=CB["green"],
             yellow=CB["yellow"], blue=CB["blue"], vermillion=CB["red"], purple=CB["purple"])
matplotlib.rcParams['axes.prop_cycle'] = cycler(
    color=[CB["blue"], CB["orange"], CB["green"], CB["red"], CB["purple"], CB["sky"]])


def tint(c, amount=0.62):
    """Lighten a hex colour toward white by `amount` (0 = unchanged, 1 = white)."""
    r, g, b = matplotlib.colors.to_rgb(c)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def panel(ax, letter, x=-0.09, y=1.03, size=FS_PANEL):
    """Bold lower-case panel letter, outside the axes (Nature panel convention)."""
    return ax.text(x, y, letter, transform=ax.transAxes, fontsize=size,
                   fontweight="bold", color=INK, ha="right", va="bottom")


def interval(ax, lo, hi, pos, horizontal=True, color=None, lw=LW_ERR, zorder=2):
    """One confidence/variation interval, drawn as a thin neutral rule UNDER the point.

    Never give an interval the weight of the estimate it qualifies (Cumming 2007).
    `color=None` keeps it neutral; pass a hue only when two series overlap and the
    rules would otherwise be unreadable, and then pass it already tinted.
    """
    c = LIGHT if color is None else color
    if horizontal:
        return ax.plot([lo, hi], [pos, pos], color=c, lw=lw, solid_capstyle="butt",
                       zorder=zorder, clip_on=False)
    return ax.plot([pos, pos], [lo, hi], color=c, lw=lw, solid_capstyle="butt",
                   zorder=zorder, clip_on=False)


def point(ax, x, y, color, filled=True, marker="o", ms=4.0, zorder=3):
    """Point estimate: filled = the claim; open = the qualified/secondary one."""
    return ax.plot([x], [y], marker=marker, ls="", ms=ms, zorder=zorder,
                   mfc=color if filled else "white", mec=color, mew=0.9)


def refline(ax, v, horizontal=False, color=LIGHT, lw=LW_RULE, ls="-", zorder=0.5):
    """A zero / chance / median reference, set back behind the data."""
    f = ax.axhline if horizontal else ax.axvline
    return f(v, color=color, lw=lw, ls=ls, zorder=zorder)


def footnote(fig, text, x=0.0, y=-0.02, size=FS_TINY, color=MID, ha="left", va="top"):
    """Figure-level footnote: method, n, and what any interval is."""
    return fig.text(x, y, text, fontsize=size, color=color, ha=ha, va=va, linespacing=1.5)


def headline(fig, text, x=0.0, y=1.0, size=FS_TITLE, weight="regular"):
    """In-figure headline. FIGURE_CONVENTIONS puts the caption in the prose; this is the
    deck/preprint-draft stand-in and is set at body weight so it never outranks the data."""
    return fig.text(x, y, text, fontsize=size, fontweight=weight, color=INK, ha="left", va="bottom")


def despine(ax, left=False, bottom=False):
    for s, off in (("left", left), ("bottom", bottom)):
        if off:
            ax.spines[s].set_visible(False)
    if left:
        ax.tick_params(axis="y", length=0)
    if bottom:
        ax.tick_params(axis="x", length=0)


def save(fig, stem):
    """Write `stem`.pdf (vector, the deliverable) and `stem`.png beside it."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png")


import os
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
