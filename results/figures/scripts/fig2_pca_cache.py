"""PC1-PC3 coordinates for Fig. 2 panel b. analysis/section_provenance_live/results/pca_plot.npz stores only PC1/PC2,
so this re-runs descriptive.py's PCA (log1p counts of the 2,048-bit count ECFP4 of the 22,208 unique lipids, 10 components,
random_state=0) and asserts that PC1/PC2 and the variance ratios equal the stored ones. Output: fig2_pca_cache.npz.
Run: python3 -I figures/scripts/fig2_pca_cache.py   (~20 s)"""
import os, json
import numpy as np
from sklearn.decomposition import PCA
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))                     # repository root
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs"))                      # this folder's outputs
PROV = os.path.join(REPO, "results", "01_provenance", "outputs")
fp = np.load(os.path.join(PROV, "cache", "il_fp.npy")); stored = np.load(os.path.join(PROV, "pca_plot.npz"))["Z"]
desc = json.load(open(os.path.join(PROV, "descriptive.json")))
pca = PCA(n_components=10, random_state=0).fit(np.log1p(fp.astype(np.float32))); Z = pca.transform(np.log1p(fp.astype(np.float32)))
for k in range(2):                                                  # PCA signs are arbitrary: align to the stored axes
    if np.dot(Z[:, k], stored[:, k]) < 0: Z[:, k] *= -1
assert np.allclose(Z[:, :2], stored, atol=1e-3), "PC1/PC2 differ from pca_plot.npz"
assert np.allclose(pca.explained_variance_ratio_[:2], desc["pca_var_ratio_pc1_pc2"], atol=1e-9)
np.savez(os.path.join(FIG, "cache", "fig2_pca_cache.npz"), Z=Z[:, :3].astype(np.float32), var=pca.explained_variance_ratio_[:3])
print("saved fig2_pca_cache.npz; variance ratios PC1-3:", np.round(pca.explained_variance_ratio_[:3], 4))
