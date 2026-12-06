# Figures

Scripts in `scripts/`, rendered files in `outputs/` (PNG and PDF), plotted data beside them as CSV. Every plotted number
is read from a cache file written by a `*_cache.py` or `*_build_cache.py` script from an earlier results folder; nothing
is typed in. `paper_plot_style.py` holds the shared style. Run order and inputs are in `results/README.md`.
Figure 1's UMAP is cached in `outputs/cache/fig1_umap_coords.csv` (the script reuses it when its key matches the data;
otherwise it recomputes it and needs `umap-learn`).
