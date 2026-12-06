"""Cache for Figure 2 panel b: within/between distance histograms AND the 1,000-shuffle permutation null.

Same seed, same pair draw, same distance and same shuffle sequence as analysis/section_provenance_live/descriptive.py
(the rng is consumed in the same order: two pair draws, then 1,000 permutations of the experiment labels). The script
asserts the medians, the within-pair count, the observed gap and the null mean/max equal results/descriptive.json.
Run: python3 -I figures/scripts/fig2_build_cache.py  (about 5 minutes) -> figures/scripts/fig2_dist_cache.npz
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))                     # repository root
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))                      # this folder's outputs
PROV = os.path.join(REPO, "results", "01_provenance", "outputs")
LIVE = PROV; R = PROV
desc = json.load(open(os.path.join(R, "descriptive.json")))
pz = np.load(os.path.join(R, "pca_plot.npz")); rec_i, rec_exp = pz["rec_i"], pz["rec_exp"].astype(str)
fp = np.load(os.path.join(PROV, "cache", "il_fp.npy")).astype(np.int16)
N = len(rec_i)
rng = np.random.default_rng(20261201); NP = 4_000_000
a = rng.integers(0, N, NP); b = rng.integers(0, N, NP); keep = a != b; a, b = a[keep], b[keep]
d = np.empty(len(a), dtype=np.float32)
for s in range(0, len(a), 20000):
    x = fp[rec_i[a[s:s + 20000]]]; y = fp[rec_i[b[s:s + 20000]]]
    d[s:s + 20000] = 1 - np.minimum(x, y).sum(1) / np.maximum(np.maximum(x, y).sum(1), 1)
lab = np.unique(rec_exp, return_inverse=True)[1]
def stat(l):
    w = l[a] == l[b]; return float(np.median(d[~w]) - np.median(d[w])), float(np.median(d[w])), float(np.median(d[~w])), int(w.sum())
obs = stat(lab)
D = desc["dist"]
assert abs(obs[1] - D["within_median"]) < 1e-6 and abs(obs[2] - D["between_median"]) < 1e-6 and obs[3] == D["n_within_pairs"] and abs(obs[0] - D["diff"]) < 1e-6
null = np.array([stat(rng.permutation(lab))[0] for _ in range(1000)])
assert abs(null.mean() - D["perm_null_mean_diff"]) < 1e-9 and abs(null.max() - D["perm_null_max_diff"]) < 1e-9, (null.mean(), null.max())
w = lab[a] == lab[b]; EDGES = np.linspace(0, 1, 101)
np.savez(os.path.join(FIG, "cache", "fig2_dist_cache.npz"), hw=np.histogram(d[w], EDGES)[0], hb=np.histogram(d[~w], EDGES)[0], edges=EDGES,
         mw=obs[1], mb=obs[2], diff=obs[0], nw=obs[3], null=null)
print("ok", obs, null.mean(), null.max(), int((null >= obs[0]).sum()), "of 1000 shuffles >= observed")
