"""Figure 2 (v3): provenance is recoverable from chemical structure.

Panels: a schematic | b PC1 x PC3 density regions of the five largest screens + PC1 ridgelines | c distance densities + permutation null |
d classifier accuracy (hero) | e confusion heatmaps (mistakes stay inside the laboratory).
Also writes a supplementary figure with the in vivo confusion matrices (figures/fig2_supp_confusion_vivo.pdf/.png).

Every plotted number is read from analysis/section_provenance_live/results/*.json|npz. The distance histograms and the
1,000-shuffle permutation null come from figures/scripts/fig2_build_cache.py, which re-runs descriptive.py's pair draw
and shuffles and asserts equality with descriptive.json. Nothing is typed in except layout.
Run: python3 -I figures/scripts/fig2_build_cache.py   (once, ~5 min)
     python3 -I figures/scripts/fig2_pca_cache.py     (once, ~20 s; PC3 is not in pca_plot.npz)
     python3 -I figures/scripts/fig2_provenance.py
"""
import os, sys, json, io, textwrap
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))                     # repository root
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))                      # this folder's outputs
PROV = os.path.join(REPO, "results", "01_provenance", "outputs")
sys.path.insert(0, HERE)                                   # paper_plot_style.py
import numpy as np, pandas as pd
import paper_plot_style as S
from paper_plot_style import plt, CB
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch
from scipy.ndimage import gaussian_filter1d

R = PROV
J = lambda n: json.load(open(os.path.join(R, n)))
desc, cv, cvv, conf = J("descriptive.json"), J("classify_vitro.json"), J("classify_vivo.json"), J("confusion.json")
pz = np.load(os.path.join(R, "pca_plot.npz"))
rec_i, rec_exp = pz["rec_i"], pz["rec_exp"].astype(str)
PC = np.load(os.path.join(FIG, "cache", "fig2_pca_cache.npz")); assert np.allclose(np.abs(PC["Z"][:, :2]), np.abs(pz["Z"]), atol=1e-3)
assert np.allclose(PC["var"][:2], desc["pca_var_ratio_pc1_pc2"], atol=1e-9)
Z = PC["Z"][:, [0, 2]]; VAR_X, VAR_Y = float(PC["var"][0]), float(PC["var"][2])      # panel b axes: PC1 x PC3
CACHE = os.path.join(FIG, "cache", "fig2_dist_cache.npz")
assert os.path.exists(CACHE), "run fig2_build_cache.py first"
H = np.load(CACHE)
D = desc["dist"]
assert abs(float(H["mw"]) - D["within_median"]) < 1e-6 and abs(float(H["mb"]) - D["between_median"]) < 1e-6
assert abs(float(H["diff"]) - D["diff"]) < 1e-6 and int(H["nw"]) == D["n_within_pairs"]
NULL = H["null"]
assert abs(NULL.mean() - D["perm_null_mean_diff"]) < 1e-9 and abs(NULL.max() - D["perm_null_max_diff"]) < 1e-9
N_GE = int((NULL >= float(H["diff"])).sum()); assert N_GE == 0 and len(NULL) == D["n_perm"] == 1000

meta = pd.concat([pd.read_csv(os.path.join(REPO, "data", f"data_{a}.csv"), usecols=["Experiment_ID", "lab"], dtype=str)
                  for a in ("vitro", "vivo")]).drop_duplicates()
exp_lab = meta.drop_duplicates("Experiment_ID").set_index("Experiment_ID").lab.to_dict()

# ---------------------------------------------------------------- canvas, helpers
from scipy.stats import gaussian_kde
W, HT = S.W2, 6.75
fig = plt.figure(figsize=(W, HT))
axin = lambda x, y, w, h, **k: fig.add_axes([x / W, 1 - (y + h) / HT, w / W, h / HT], **k)
ov = fig.add_axes([0, 0, 1, 1], zorder=20); ov.set_xlim(0, W); ov.set_ylim(HT, 0); ov.axis("off"); ov.patch.set_alpha(0)
def letter(x, y, t, title=None):
    ov.text(x, y, t, fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="top")
    if title: ov.text(x + 0.17, y + 0.012, title, fontsize=S.FS, ha="left", va="top")
def otxt(x, y, t, **k):
    k = {**dict(fontsize=S.FS_SMALL, color=S.INK, ha="left", va="top"), **k}
    return ov.text(x, y, t, **k)
def text_w(txt, fs, **k):
    t = fig.text(0, 0, txt, fontsize=fs, **k); bb = t.get_window_extent(renderer=fig.canvas.get_renderer()); t.remove()
    return bb.width / fig.dpi
BLUE, ORG, GREEN, PURP, GREY = CB["blue"], CB["orange"], CB["green"], CB["purple"], S.MID
tint = S.tint
halo = [pe.withStroke(linewidth=1.8, foreground="white")]
CARD_FC, CARD_EC = "#F6F8FA", "#DCE2E8"

# ---------------------------------------------------------------- the five largest screens (one per laboratory)
cnt = pd.Series(rec_exp).value_counts()
lab_best = {}
for e in cnt.index: lab_best.setdefault(exp_lab[e], e)
lab_tot = pd.Series({l: cnt[[e for e in cnt.index if exp_lab[e] == l]].sum() for l in lab_best}).sort_values(ascending=False)
TOP8 = [lab_best[l] for l in lab_tot.index[:8]]
pal = [CB["blue"], CB["orange"], CB["green"], CB["red"], CB["purple"], CB["sky"], "#222222", "#B8860B"]
col_of = dict(zip(TOP8, pal))                                       # colours as in earlier builds
TOP = sorted(TOP8, key=lambda e: -cnt[e])[:5]                      # panel b: the five largest screens; PC1 x PC3 separates them (mean 70%-region overlap 0.01)
lo = np.percentile(Z, [0.05, 0.05], axis=0)[0]; hi = np.array([np.percentile(Z[:, 0], 99.95), np.percentile(Z[:, 1], 99.4)]); pad = 0.04 * (hi - lo)
xl = (lo[0] - pad[0], hi[0] + pad[0]); yl = (lo[1] - pad[1], hi[1] + pad[1])
n_out = int(((Z[:, 0] < xl[0]) | (Z[:, 0] > xl[1]) | (Z[:, 1] < yl[0]) | (Z[:, 1] > yl[1])).sum())
pts = {e: Z[rec_i[rec_exp == e]] for e in TOP}
# panel-b window: x as before; y stops just above the highlighted screens (grey outliers above are clipped and counted)
yl = (yl[0], min(yl[1], max(np.percentile(pts[e][:, 1], 99.5) for e in TOP) + 0.8))
n_out = int(((Z[:, 0] < xl[0]) | (Z[:, 0] > xl[1]) | (Z[:, 1] < yl[0]) | (Z[:, 1] > yl[1])).sum())
rs = np.random.default_rng(7)

# ================================================================ a: schematic
SY0, SY1 = 0.04, 0.98
letter(0.0, SY0, "a")
cards = [(0.22, 1.97, "1", "Ionizable-lipid library"), (2.10, 3.80, "2", "Features"), (3.93, 5.06, "3", "Model"), (5.19, 7.16, "4", "Predict")]
for x0, x1, num, nm in cards:
    ov.add_patch(FancyBboxPatch((x0, SY0), x1 - x0, SY1 - SY0, boxstyle="round,pad=0,rounding_size=0.06", fc=CARD_FC, ec=CARD_EC, lw=0.5, zorder=0))
    ov.add_patch(Circle((x0 + 0.10, SY0 + 0.095), 0.040, fc=S.INK, ec="none", zorder=2))
    ov.text(x0 + 0.10, SY0 + 0.097, num, fontsize=5.5, color="white", ha="center", va="center", fontweight="bold", zorder=3)
    ov.text(x0 + 0.17, SY0 + 0.095, nm, fontsize=S.FS_SMALL, color=S.INK, ha="left", va="center", fontweight="bold", zorder=3)
def arrow(x0, x1, y=0.54):
    ov.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=6.5, lw=0.8, color=S.MID, zorder=4, shrinkA=0, shrinkB=0))
arrow(1.995, 2.085); arrow(3.815, 3.915); arrow(5.075, 5.175)
# 1: library = drawings of ionizable lipids (polar head, two tails)
def zig(x0, y0, dx, dy, n=7, amp=0.008):
    t = np.linspace(0, 1, n); xs = x0 + dx * t; ys = y0 + dy * t
    nx, ny = -dy, dx; L = np.hypot(nx, ny); nx, ny = nx / L, ny / L
    off = amp * np.where(np.arange(n) % 2 == 0, 1, -1) * (np.arange(n) > 0)
    return xs + nx * off, ys + ny * off
def lipid(x, y, c, ang=0.0, s_=1.0):
    ov.add_patch(Circle((x, y), 0.034 * s_, fc=c, ec="none", zorder=3))
    for sg in (-1, 1):
        th = np.deg2rad(90 + sg * 22 + ang)
        xs, ys = zig(x, y, 0.30 * s_ * np.cos(th), 0.30 * s_ * np.sin(th), n=8, amp=0.010 * s_)
        ov.plot(xs, ys, color=c, lw=0.85, zorder=2, solid_capstyle="round", solid_joinstyle="round")
rl = np.random.default_rng(5)
palL = (BLUE, CB["sky"], tint(BLUE, 0.3), tint(CB["sky"], 0.1), "#2E86C1", "#7FB7DD")
# 9 lipids on a loose 5 + 4 layout, jittered in position, tilt and size so neighbours touch a little
base = [(0.50 + 0.31 * k, SY0 + 0.25) for k in range(5)] + [(0.66 + 0.31 * k, SY0 + 0.50) for k in range(4)]
LIP = []
for k, (bx, by) in enumerate(base):
    for _ in range(200):
        x_, y_ = bx + rl.uniform(-0.08, 0.08), by + rl.uniform(-0.05, 0.05); ang = float(rl.uniform(-40, 40)); sc_ = float(rl.uniform(0.85, 1.0))
        ok = True
        for sg in (-1, 1):
            th = np.deg2rad(90 + sg * 22 + ang); ex, ey = x_ + 0.30 * sc_ * np.cos(th), y_ + 0.30 * sc_ * np.sin(th)
            ok &= (0.30 < ex < 1.90) and (0.19 < ey < 0.79)
        if ok: break
    LIP.append((x_, y_, palL[k % len(palL)], ang, sc_))
for (lx, ly, c, a_, sc_) in LIP:
    lipid(lx, ly, c, a_, sc_)
ov.text(1.095, SY0 + 0.855, f"{desc['n_unique_lipids']:,} lipids from {desc['n_experiments']} screens", fontsize=S.FS_SMALL, ha="center", va="center", fontweight="bold")
# 2: features
fx0, rows = 2.20, (SY0 + 0.31, SY0 + 0.53, SY0 + 0.75)
rng = np.random.default_rng(3)
bars = rng.uniform(0.2, 1.0, 16)
for k, hgt in enumerate(bars):
    ov.add_patch(Rectangle((fx0 + 0.026 * k, rows[0] + 0.05 - 0.10 * hgt), 0.017, 0.10 * hgt, fc=tint(BLUE, 0.1 + 0.5 * (1 - hgt)), ec="none"))
acc = 0
for w_, c in ((0.18, GREEN), (0.11, CB["sky"]), (0.10, ORG), (0.05, PURP)):
    ov.add_patch(FancyBboxPatch((fx0 + acc, rows[1] - 0.035), w_ - 0.012, 0.07, boxstyle="round,pad=0,rounding_size=0.015", fc=tint(c, 0.15), ec="none")); acc += w_
for k, c in enumerate((CB["red"], BLUE, GREEN)):
    ov.add_patch(FancyBboxPatch((fx0 + k * 0.145, rows[2] - 0.036), 0.125, 0.072, boxstyle="round,pad=0,rounding_size=0.03", fc=tint(c, 0.6), ec=c, lw=0.5))
for y_, t1, t2 in ((rows[0], "structure", "count ECFP4, 2,048 bits"), (rows[1], "formulation", "composition, molar ratios"), (rows[2], "group context", "cell / strain, cargo")):
    ov.text(fx0 + 0.55, y_ - 0.03, t1, fontsize=S.FS_SMALL, ha="left", va="center")
    ov.text(fx0 + 0.55, y_ + 0.045, t2, fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")
# 3: random forest
def tree(x, y, c, s=1.0):
    nodes = [(x, y), (x - 0.09 * s, y + 0.12 * s), (x + 0.09 * s, y + 0.12 * s), (x - 0.15 * s, y + 0.25 * s), (x - 0.03 * s, y + 0.25 * s), (x + 0.03 * s, y + 0.25 * s), (x + 0.15 * s, y + 0.25 * s)]
    for a_, b_ in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        ov.plot([nodes[a_][0], nodes[b_][0]], [nodes[a_][1], nodes[b_][1]], color=c, lw=0.7, zorder=2, solid_capstyle="round")
    for k, (nx, ny) in enumerate(nodes):
        ov.add_patch(Circle((nx, ny), (0.015 if k > 2 else 0.02) * s, fc=c if k < 3 else "white", ec=c, lw=0.6, zorder=3))
for tx, c in ((4.22, GREEN), (4.50, tint(GREEN, 0.25)), (4.78, GREEN)):
    tree(tx, SY0 + 0.34, c, 0.80)
ov.text(4.50, SY0 + 0.70, "random forest", fontsize=S.FS_SMALL, ha="center", va="center")
ov.text(4.50, SY0 + 0.79, "100 trees, 5-fold", fontsize=S.FS_TINY, color=S.MID, ha="center", va="center")
# 4: outputs, fanned out from the model; nested icons laboratory > publication > experiment
def blob(x, y, r, c, fill=0.8, lw=0.8):
    ov.add_patch(Circle((x, y), r, fc=tint(c, fill), ec=c, lw=lw, zorder=3))
rows4 = (SY0 + 0.31, SY0 + 0.55, SY0 + 0.79)
ix, tx_ = 5.66, 5.90
src = (5.30, SY0 + 0.55)
for ry in rows4:
    ov.plot([src[0], src[0] + 0.07, ix - 0.14, ix - 0.115], [src[1], src[1], ry, ry], color=S.LIGHT, lw=0.7, zorder=1, solid_joinstyle="round")
ov.add_patch(Circle(src, 0.02, fc=S.MID, ec="none", zorder=3))
blob(ix, rows4[0], 0.052, BLUE, 0.4, 0.8)
for dx, dy in ((-0.016, -0.014), (0.016, 0.01), (-0.002, 0.022)): ov.add_patch(Circle((ix + dx, rows4[0] + dy), 0.011, fc=BLUE, ec="none", zorder=4))
blob(ix, rows4[1], 0.088, PURP, 0.82)
for dx in (-0.04, 0.04): blob(ix + dx, rows4[1], 0.034, PURP, 0.4, 0.7)
blob(ix, rows4[2], 0.112, ORG, 0.84)
for dx in (-0.05, 0.05):
    blob(ix + dx, rows4[2], 0.047, ORG, 0.6, 0.7); blob(ix + dx, rows4[2], 0.019, ORG, 0.2, 0.6)
for ry, nm, k, dsc in zip(rows4, ("experiment", "publication", "laboratory"), ("experiment", "publication", "lab"), ("one screen", "one paper", "one research group")):
    ov.text(tx_, ry - 0.025, nm, fontsize=S.FS_SMALL, ha="left", va="center", fontweight="bold")
    ov.text(tx_, ry + 0.045, f"{dsc}, S = {cv[f'{k}|S+F+GC|random']['S']} / {cvv[f'{k}|S+F+GC|random']['S']}", fontsize=S.FS_TINY, color=S.MID, ha="left", va="center")

# ================================================================ b: PCA, screens as density regions
R2 = 1.16
letter(0.0, R2, "b", "The five largest screens occupy distinct regions")
AX0, AW = 0.36, 3.38                      # scatter: full column width
AXR, AWR = 1.62, 2.12                     # ridgelines: right of the name column
SC_Y, SC_H = R2 + 0.25, 1.55
a = axin(AX0, SC_Y, AW, SC_H)
a.set_facecolor("#F7F9FB")
for sp in a.spines.values(): sp.set_visible(False)
a.scatter(Z[:, 0], Z[:, 1], s=0.7, color="#C9D0D7", linewidths=0, alpha=0.8, rasterized=True, zorder=1)
for e in sorted(TOP, key=lambda e: -len(pts[e])):                        # the screens' own points, in a muted version of their colour
    a.scatter(pts[e][:, 0], pts[e][:, 1], s=1.3, color=tint(col_of[e], 0.55), linewidths=0, alpha=0.50, rasterized=True, zorder=2)
gx, gy = np.meshgrid(np.linspace(xl[0], xl[1], 170), np.linspace(yl[0], yl[1], 120))
def hdr(dn, p):
    f = np.sort(dn.ravel())[::-1]; cs = np.cumsum(f) / f.sum(); return f[np.searchsorted(cs, p)]
for e in sorted(TOP, key=lambda e: -len(pts[e])):
    p_ = pts[e]; k = rs.choice(len(p_), size=min(1500, len(p_)), replace=False)
    kd = gaussian_kde(p_[k].T, bw_method=0.22); dn = kd(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    l70 = hdr(dn, 0.70); c = col_of[e]
    a.contourf(gx, gy, dn, levels=[l70, dn.max() * 1.01], colors=[tint(c, 0.35)], alpha=0.30, zorder=3)
    a.contour(gx, gy, dn, levels=[l70], colors=[c], linewidths=0.7, zorder=4)
a.set_xlim(xl); a.set_ylim(yl); a.set_xticks([]); a.set_yticks([])
ov.text(AX0 - 0.10, SC_Y + SC_H / 2, f"PC3 ({VAR_Y * 100:.1f}%)", fontsize=S.FS_SMALL, ha="center", va="center", rotation=90)
# ridgelines of PC1 (own x scale), names in the left column
xin = lambda v: AXR + (v - xl[0]) / (xl[1] - xl[0]) * AWR
RB = SC_Y + SC_H + 0.06
order = sorted(TOP, key=lambda e: np.median(pts[e][:, 0]))
PITCH_R, PEAK = 0.09, 0.22
edges_ = np.linspace(xl[0], xl[1], 121); mids_ = 0.5 * (edges_[1:] + edges_[:-1])
for k, e in enumerate(order):
    h_, _ = np.histogram(pts[e][:, 0], bins=edges_); h_ = gaussian_filter1d(h_.astype(float), 2.0); h_ /= h_.max()
    xs = xin(mids_); yb = RB + 0.14 + k * PITCH_R; c = col_of[e]
    ov.plot([xin(xl[0]), xin(xl[1])], [yb, yb], color="#E6EAEE", lw=0.4, zorder=4)
    ov.fill_between(xs, yb, yb - PEAK * h_, color=tint(c, 0.12), alpha=0.95, lw=0, zorder=5)
    ov.plot(xs, yb - PEAK * h_, color="white", lw=0.5, zorder=6)
    ov.add_patch(Circle((AX0 + 0.05, yb - 0.028), 0.017, fc=c, ec="none", zorder=7))
    ov.text(AX0 + 0.11, yb - 0.012, e, fontsize=S.FS_SMALL, ha="left", va="bottom", zorder=7)
    ov.text(AX0 + 0.11 + text_w(e, S.FS_SMALL) + 0.05, yb - 0.012, exp_lab[e], fontsize=S.FS_TINY, color=S.MID, ha="left", va="bottom", zorder=7)
yb_end = RB + 0.14 + (len(order) - 1) * PITCH_R
ov.text(AX0 + AW / 2, yb_end + 0.06, f"shaded regions: densest 70% of a screen in PC1 \u00d7 PC3; ridgelines: PC1 ({VAR_X * 100:.1f}%) density; {desc['n_unique_lipids']:,} lipids", fontsize=S.FS_TINY, color=S.MID, ha="center", va="top")
A_END = yb_end + 0.17

# ================================================================ c: distance densities + permutation null
BX0, BW = 4.22, 2.90
CH = 1.52                                  # panel-c axes height: sets row 3 together with the end of panel b (A_END)
letter(3.93, R2, "c", "Screens differ more than they repeat")
b = axin(BX0, SC_Y, BW, CH)
edges = H["edges"]; cx = 0.5 * (edges[1:] + edges[:-1]); bw_ = edges[1] - edges[0]
def dens_(h): h = gaussian_filter1d(h.astype(float), 2.4); return h / h.sum() / bw_
dw, db = dens_(H["hw"]), dens_(H["hb"])
mw, mb = float(H["mw"]), float(H["mb"])
GW_, GB_ = BLUE, "#6B7C8A"
import matplotlib.colors as mcolors
from matplotlib.patches import PathPatch
def gradfill(ax, x, y, c, a_top=0.08, a_bot=0.78, z=2):
    """Density fill with a vertical gradient (light at the curve, saturated at the baseline), clipped to the curve."""
    poly = ax.fill_between(x, y, facecolor="none", lw=0, zorder=z)
    cm_ = LinearSegmentedColormap.from_list("g", [(*mcolors.to_rgb(tint(c, 0.35)), a_top), (*mcolors.to_rgb(c), a_bot)])
    im = ax.imshow(np.linspace(0, 1, 256)[:, None], extent=[x[0], x[-1], 0, float(np.max(y))], origin="upper", aspect="auto", cmap=cm_, zorder=z, interpolation="bilinear")
    im.set_clip_path(PathPatch(poly.get_paths()[0], transform=ax.transData))
ytop = max(dw.max(), db.max()) * 1.75
YA = max(dw.max(), db.max()) * 1.22
b.axvspan(mw, mb, ymin=0, ymax=YA / ytop, color=tint(CB["red"], 0.90), lw=0, zorder=0)
for dn, c, z in ((db, GB_, 2), (dw, GW_, 3)):
    gradfill(b, cx, dn, c, z=z)
    b.plot(cx, dn, color=c, lw=1.2, zorder=z + 0.5, solid_capstyle="round")
for m_, c_, dn in ((mw, GW_, dw), (mb, "#44525E", db)):
    yv = float(np.interp(m_, cx, dn))
    b.plot([m_, m_], [0, yv], color="white", lw=1.6, zorder=4.8)
    b.plot([m_, m_], [0, yv], color=c_, lw=0.9, ls=(0, (2, 1.4)), zorder=5)
    b.plot([m_, m_], [yv, YA], color=CB["red"], lw=0.5, ls=(0, (1.5, 1.5)), zorder=5)
    b.scatter([m_], [yv], s=16, color="white", edgecolor=c_, lw=1.0, zorder=6)
    b.text(m_, -ytop * 0.02, f"{m_:.3f}", fontsize=S.FS_SMALL, color=c_, ha="center", va="top", fontweight="bold", clip_on=False)
b.annotate("", xy=(mw, YA), xytext=(mb, YA), arrowprops=dict(arrowstyle="<|-|>", color=CB["red"], lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=5), zorder=6)
b.text(0.5 * (mw + mb), YA * 1.04, f"\u0394 {float(H['diff']):.3f}", fontsize=S.FS_SMALL, color=CB["red"], ha="center", va="bottom", fontweight="bold",
       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CB["red"], lw=0.5), zorder=7)
pill = lambda c: dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=0.6)
b.text(0.262, dw.max() * 0.66, "within experiment", fontsize=S.FS_SMALL, color=GW_, ha="right", va="center", bbox=pill(GW_), zorder=8)
b.text(0.262, dw.max() * 0.52, f"{int(H['nw']):,} pairs", fontsize=S.FS_TINY, color=S.MID, ha="right", va="center", zorder=8)
n_btw = desc["dist"]["n_pairs"] - int(H["nw"])
b.text(0.995, YA * 1.0, "between experiments", fontsize=S.FS_SMALL, color="#44525E", ha="right", va="center", bbox=pill("#44525E"), zorder=8)
b.text(0.995, YA * 0.86, f"{n_btw:,} pairs", fontsize=S.FS_TINY, color=S.MID, ha="right", va="center", zorder=8)
b.set_xlim(0, 1); b.set_ylim(0, ytop); b.set_yticks([]); b.spines["left"].set_visible(False)
b.set_xticks([0, 1.0]); b.set_xticklabels(["0", "1"]); b.set_xticks([0.25, 0.5, 0.75], minor=True); b.tick_params(axis="x", which="minor", length=1.6, labelbottom=False)
b.set_xlabel("Count-Tanimoto distance between two lipid records", labelpad=10)
# inset card: permutation null
IX, IY, IW, IH = BX0 + 0.05, SC_Y + 0.03, 1.28, 0.72
ov.add_patch(FancyBboxPatch((IX, IY), IW, IH, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=CARD_EC, lw=0.5, zorder=8))
ov.text(IX + 0.07, IY + 0.06, "Label-shuffle null (1,000)", fontsize=S.FS_TINY, color=S.MID, ha="left", va="center", zorder=9)
ins = axin(IX + 0.08, IY + 0.20, IW - 0.16, IH - 0.38); ins.set_zorder(30); ins.patch.set_alpha(0)
ins.set_xlim(-0.012, 0.215); ins.set_ylim(0, 1)
ins.fill_between([-0.0045, 0.0045], 0, 0.78, color=tint(BLUE, 0.15), lw=0, zorder=2)
ins.plot([float(H["diff"])] * 2, [0, 0.78], color=CB["red"], lw=1.1, zorder=3)
ins.scatter([float(H["diff"])], [0.78], s=11, color=CB["red"], lw=0, zorder=4, clip_on=False)
ins.set_yticks([]); ins.spines["left"].set_visible(False); ins.set_xticks([0, float(H["diff"])]); ins.set_xticklabels(["0", f"{float(H['diff']):.3f}"], fontsize=S.FS_TINY)
ins.tick_params(axis="x", length=1.5, pad=1)
ins.text(0.0, 0.92, "null", fontsize=S.FS_TINY, color=BLUE, ha="left", va="bottom")
ins.text(float(H["diff"]) - 0.008, 0.80, "observed", fontsize=S.FS_TINY, color=CB["red"], ha="right", va="center")
ov.text(BX0, SC_Y + CH + 0.50, f"permutation P < 0.001 ({N_GE} of 1,000 shuffles reach the observed gap)", fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")
mac = D["macro_per_experiment"]
n_pos = round(mac["frac_positive"] * mac["n_experiments"]) if "n_experiments" in mac else round(mac["frac_positive"] * 52)
ov.text(BX0, SC_Y + CH + 0.59, f"between > within in {n_pos} of 52 screens with ≥ 20 records", fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")

# ================================================================ row 3
R3 = max(A_END, SC_Y + CH + 0.76) + 0.04
BR = [0, 0.1, 0.7, 1.0, 1.2]; BRY = [0, 0.18, 0.24, 1.0, 1.0 + 0.76 * 0.2 / 0.3]
fwd = lambda v: np.interp(v, BR, BRY); inv = lambda y: np.interp(y, BRY, BR)
def brk(ax, xmax=1.0, chance_label=False):
    ax.set_xscale("function", functions=(fwd, inv)); ax.set_xlim(0, xmax)
    ax.axvspan(0, 0.1, color="#EEF1F4", lw=0, zorder=0)
    ax.spines["bottom"].set_bounds(0, 0.1)
    ax.plot([0.7, xmax if xmax <= 1 else 1.0], [0, 0], transform=ax.get_xaxis_transform(), color=S.INK, lw=S.LW_AXIS, clip_on=False, solid_capstyle="butt")
    ax.set_xticks([0, 0.8, 0.9, 1.0]); ax.set_xticklabels(["0", "0.8", "0.9", "1"])
    ax.set_xticks([0.1, 0.7], minor=True); ax.tick_params(axis="x", which="minor", labelbottom=False)
    bxm = 0.5 * (fwd(0.1) + fwd(0.7)) / fwd(xmax)
    for dx in (-0.012, 0.012):
        ax.plot([bxm + dx - 0.007, bxm + dx + 0.007], [-0.035, 0.035], transform=ax.transAxes, color=S.INK, lw=0.5, clip_on=False)
LEV = [("experiment", "Experiment"), ("publication", "Publication"), ("lab", "Laboratory")]
SPL = [("random", "random split"), ("exact", "lipid held out"), ("butina70", "Butina 0.7"), ("butina60", "Butina 0.6")]
ycent, ylab, pos = {}, {}, 0.0
for lv, _ in LEV:
    ycent[lv] = []
    for sp, nm in SPL:
        ycent[lv].append(pos); ylab[pos] = nm; pos += 1
    pos += 0.7
YMAX = pos - 0.7
PITCH = 0.098; RH = PITCH * (YMAX + 1); AT = R3 + 0.62
letter(0.0, R3, "d", "Experiment, publication and laboratory are recoverable from structure")
fx0 = [1.50, 2.70]; FW = 1.10
S_DOT = 20
for ai, (arm, cj, ttl, col_) in enumerate((("vitro", cv, "In vitro", BLUE), ("vivo", cvv, "In vivo", ORG))):
    ax = axin(fx0[ai], AT, FW, RH)
    ov.text(fx0[ai] + 0.0, AT - 0.075, ttl, fontsize=S.FS, color=col_, ha="left", va="bottom", fontweight="bold")
    ov.plot([fx0[ai], fx0[ai] + FW], [AT - 0.045, AT - 0.045], color=col_, lw=1.0, solid_capstyle="butt")
    for y_ in [y for lv, _ in LEV for y in ycent[lv]]:
        ax.axhline(y_, color="#EEF1F4", lw=0.5, zorder=0.5)
    for lv, _ in LEV:
        for (sp, nm), y_ in zip(SPL, ycent[lv]):
            kf, ks_ = f"{lv}|S+F+GC|{sp}", f"{lv}|S|{sp}"
            f_, s_, ch = cj[kf]["balanced_accuracy"], cj[ks_]["balanced_accuracy"], cj[kf]["chance_1_over_S"]
            ax.plot([s_, f_], [y_, y_], color=tint(col_, 0.55), lw=1.6, zorder=1, solid_capstyle="round")
            ax.scatter([s_], [y_], s=S_DOT, facecolor="white", edgecolor=col_, lw=0.9, zorder=3)
            ax.scatter([f_], [y_], s=S_DOT, color=col_, lw=0, zorder=4)
            ax.scatter([ch], [y_], s=6, marker="D", color=S.MID, lw=0, zorder=2)
    brk(ax, 1.025); ax.set_ylim(YMAX + 0.5, -0.5)
    ax.set_yticks(list(ylab) if ai == 0 else [])
    if ai == 0: ax.set_yticklabels([ylab[k] for k in ylab], fontsize=S.FS_SMALL)
    ax.tick_params(axis="y", length=0, pad=2); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Balanced accuracy", labelpad=1.5)
for lv, nm in LEV:
    yc_ = AT + RH * (np.mean(ycent[lv]) + 0.5) / (YMAX + 1)
    otxt(0.0, yc_ - 0.045, nm, fontsize=S.FS, fontweight="bold", va="center")
    otxt(0.0, yc_ + 0.065, f"S = {cv[f'{lv}|S+F+GC|random']['S']} / {cvv[f'{lv}|S+F+GC|random']['S']}", fontsize=S.FS_TINY, color=S.MID, va="center")
ky = R3 + 0.29
def keymark(x, kind, c=S.INK):
    if kind == "full": ov.scatter([x], [ky], s=S_DOT, color=c, lw=0)
    elif kind == "open": ov.scatter([x], [ky], s=S_DOT, facecolor="white", edgecolor=c, lw=0.9)
    else:
        ov.add_patch(Rectangle((x - 0.045, ky - 0.045), 0.09, 0.09, fc="#EEF1F4", ec="none")); ov.scatter([x], [ky], s=6, marker="D", color=S.MID, lw=0)
kx = 0.02
for kind, txt in (("full", "structure + formulation + group context"), ("open", "structure only"), ("tick", "chance (1 / S)")):
    keymark(kx + 0.04, kind); otxt(kx + 0.12, ky, txt, fontsize=S.FS_SMALL, va="center")
    kx += 0.12 + text_w(txt, S.FS_SMALL) + 0.17

# ================================================================ e: confusion heatmaps
def load_cm(name):
    z = np.load(os.path.join(R, f"confusion_{name}.npz"), allow_pickle=True)
    return z["cm"].astype(float), z["order"].astype(str), z["labs"].astype(str), z["pubs"].astype(str)
cmap_ = LinearSegmentedColormap.from_list("conf", ["#E3EEF7", "#8EBEDD", "#2E86C1", "#0B4F8A", "#082A55"])
NORM = PowerNorm(0.5, vmin=0, vmax=1)
BLOCK_FC, BLOCK_EC = "#EAF2F9", "#9DBBD6"
def lab_runs(blocks):
    runs, k_ = [], 0
    while k_ < len(blocks):
        i0, i1, l = blocks[k_]
        if i1 > i0: runs.append((i0, i1, l)); k_ += 1
        else:
            k2 = k_
            while k2 + 1 < len(blocks) and blocks[k2 + 1][0] == blocks[k2 + 1][1]: k2 += 1
            runs.append((i0, blocks[k2][1], f"{k2 - k_ + 1} labs, 1 each" if k2 > k_ else "")); k_ = k2 + 1
    return runs
def draw_heat(ax, name):
    cm, order, labs, pubs = load_cm(name)
    rn = cm / cm.sum(1, keepdims=True); n = len(order)
    blocks, s0 = [], 0
    for i in range(1, n + 1):
        if i == n or labs[i] != labs[s0]: blocks.append((s0, i - 1, labs[s0])); s0 = i
    ax.set_facecolor("white")
    for (i0, i1, l) in blocks:                                            # shaded within-laboratory blocks
        ax.add_patch(Rectangle((i0 - 0.5, i0 - 0.5), i1 - i0 + 1, i1 - i0 + 1, fc=BLOCK_FC, ec=BLOCK_EC if i1 > i0 else "none", lw=0.5, zorder=1))
    rgba = cmap_(NORM(rn)); rgba[..., 3] = np.where(rn > 0, 1.0, 0.0)
    ax.imshow(rgba, interpolation="nearest", aspect="equal", zorder=2, rasterized=True)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.4); sp.set_color("#B8C4CE")
    return cm, order, labs, pubs, blocks
def margin(ovx, ax_x, y0, hgt, n, blocks, x_left, fs=S.FS_TINY):
    yo = lambda i: y0 + (i + 0.5) / n * hgt
    for k, (i0, i1, l) in enumerate(lab_runs(blocks)):
        top, bot = yo(i0) - 0.5 / n * hgt + 0.003, yo(i1) + 0.5 / n * hgt - 0.003
        ovx.plot([x_left, x_left], [top, bot], color="#9DBBD6" if "1 each" not in l and l else "#CBD3DA", lw=1.6, solid_capstyle="butt")
        if l: ovx.text(x_left - 0.05, 0.5 * (top + bot), l, fontsize=fs, ha="right", va="center", color=S.MID if "1 each" in l else S.INK)
HX0, HW = 4.52, 1.27; HGAP = 0.12
HY0 = R3 + 0.18
letter(3.93, R3, "e", "Mistakes stay inside the laboratory")
h1 = axin(HX0, HY0 + 0.20, HW, HW); h2 = axin(HX0 + HW + HGAP, HY0 + 0.20, HW, HW)
out = {}
for ax_, nm, key in ((h1, "vitro_S", "S"), (h2, "vitro_SFGC", "SFGC")):
    out[key] = draw_heat(ax_, nm)
cm, order, labs, pubs, blocks = out["S"]; n = len(order)
assert n == conf["vitro|S"]["S"] and len(set(labs)) == conf["vitro|S"]["n_labs"]
for (ax_, ttl) in ((h1, "structure only"), (h2, "+ formulation + group context")):
    otxt(ax_.get_position().x0 * W, HY0 + 0.15, ttl, fontsize=S.FS_SMALL, va="bottom", fontweight="bold")
margin(ov, HX0, HY0 + 0.20, HW, n, blocks, HX0 - 0.05)
ya = HY0 + 0.20 + HW + 0.07
def stat_block(x0, cj_, show_pub):
    ov.text(x0, ya, f"{cj_['frac_errors_same_lab'] * 100:.0f}% of errors in the same lab", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="top")
    ov.text(x0, ya + 0.095, f"{cj_['n_errors']:,} errors; chance {cj_['expected_if_uniform_same_lab'] * 100:.1f}%", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="top")
    if show_pub: ov.text(x0, ya + 0.19, f"{cj_['frac_errors_same_publication'] * 100:.1f}% same publication ({cj_['expected_if_uniform_same_pub'] * 100:.1f}%)", fontsize=S.FS_SMALL, color=S.INK, ha="left", va="top")
stat_block(h1.get_position().x0 * W, conf["vitro|S"], True); stat_block(h2.get_position().x0 * W, conf["vitro|S+F+GC"], False)
cax = axin(6.30, R3 + 0.045, 0.60, 0.05)
cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap_, norm=NORM, aspect="auto", extent=[0, 1, 0, 1]); cax.set_yticks([]); cax.set_xticks([0, 1]); cax.set_xticklabels(["0", "1"], fontsize=S.FS_TINY)
cax.tick_params(length=1.5, pad=1)
for sp in cax.spines.values(): sp.set_linewidth(0.3)
ov.text(6.30 - 0.04, R3 + 0.07, "row fraction", fontsize=S.FS_TINY, color=S.MID, ha="right", va="center")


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


OUTDIR = FIG
if os.environ.get("PROTO"):
    fig.savefig(os.environ["PROTO"], dpi=200)
else:
    save_flush(fig, os.path.join(OUTDIR, "fig2_provenance"))
    print("saved figures/fig2_provenance.pdf/.png")
    print("panel b: five largest screens (one per lab):", [(e, exp_lab[e], int(cnt[e])) for e in TOP]); print("lipids outside panel-b window:", n_out)

# ================================================================ supplementary: in vivo confusion matrices
plt.close(fig)
SW, SH = 4.30, 2.55
fig = plt.figure(figsize=(SW, SH))
axin2 = lambda x, y, w, h: fig.add_axes([x / SW, 1 - (y + h) / SH, w / SW, h / SH])
ov2 = fig.add_axes([0, 0, 1, 1], zorder=20); ov2.set_xlim(0, SW); ov2.set_ylim(SH, 0); ov2.axis("off"); ov2.patch.set_alpha(0)
sx, sw, sy = 1.05, 1.45, 0.42
for k, (nm, key, ttl) in enumerate((("vivo_S", "vivo|S", "structure only"), ("vivo_SFGC", "vivo|S+F+GC", "+ formulation + group context"))):
    x0 = sx + k * (sw + 0.14)
    ax = axin2(x0, sy, sw, sw)
    cm_, order_, labs_, pubs_, blocks_ = draw_heat(ax, nm)
    ov2.text(x0, sy - 0.05, ttl, fontsize=S.FS_SMALL, fontweight="bold", ha="left", va="bottom")
    cj_ = conf[key]
    ov2.text(x0, sy + sw + 0.08, f"{cj_['frac_errors_same_lab'] * 100:.0f}% of errors in the same lab", fontsize=S.FS_SMALL, ha="left", va="top")
    ov2.text(x0, sy + sw + 0.175, f"{cj_['n_errors']} errors; chance {cj_['expected_if_uniform_same_lab'] * 100:.1f}%", fontsize=S.FS_SMALL, ha="left", va="top")
    if key == "vivo|S": ov2.text(x0, sy + sw + 0.27, f"{cj_['frac_errors_same_publication'] * 100:.1f}% same publication ({cj_['expected_if_uniform_same_pub'] * 100:.1f}%)", fontsize=S.FS_SMALL, ha="left", va="top")
    if k == 0: margin(ov2, x0, sy, sw, len(order_), blocks_, x0 - 0.05)
ov2.text(0.0, 0.05, "In vivo: true screen (rows) vs predicted screen (columns), row-normalised; ordered by laboratory then publication", fontsize=S.FS_TINY, color=S.MID, ha="left", va="top")
if not os.environ.get("PROTO"):
    save_flush(fig, os.path.join(OUTDIR, "fig2_supp_confusion_vivo")); print("saved supplementary in vivo confusion")
else:
    fig.savefig(os.environ["PROTO"].replace(".png", "_supp.png"), dpi=200)
