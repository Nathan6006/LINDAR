"""E08: ascertainment / bounds. (a) corpus-level census of cross-setting coverage; (b) per same-publication pair: selected share, known share of
in vitro-orderable pairs, Manski-type concordance bounds (unknown ordering counts 0..1; observed ties 0.5), selection gap in vitro percentile;
(c) range-restriction simulation: given the observed selection (the matched items' full-block vitro percentiles), what rho_obs would a true bivariate-normal rho produce?"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import p3lib, e_common as ec

vt = ec.lipid_tab("vitro", by_cargo=True); vv = ec.lipid_tab("vivo", by_cargo=True)
out = {}
# (a) corpus census
li_vt = set(vt.IL_SMILES); li_vv = set(vv.IL_SMILES); sh = li_vt & li_vv
out["census"] = dict(vitro_lipids=len(li_vt), vivo_lipids=len(li_vv), shared_exact=len(sh), shared_share_of_vitro=len(sh) / len(li_vt), shared_share_of_vivo=len(sh) / len(li_vv),
                     vitro_labs=vt.lab.nunique(), vivo_labs=vv.lab.nunique(), labs_with_both=len(set(vt.lab) & set(vv.lab)),
                     pubs_with_both=len(set(vt.pmid) & set(vv.pmid)), vitro_blocks=vt.eblock.nunique(), vivo_blocks=vv.eblock.nunique())
sp = vt[vt.pmid.isin(set(vv.pmid))]
out["census"]["vitro_items_in_pubs_with_vivo"] = int(len(sp)); out["census"]["vitro_items_total"] = int(len(vt))
P = ec.pair_frames(vt, vv, "pmid", 1)   # all matched pairs incl. tiny
rows = []
for meta, m in P:
    n, k = meta["n_vitro_block"], len(m)
    # build full in-vitro block percentile for matched and unmatched
    g = vt[(vt.eblock == meta["vitro_block"]) & (vt.cargo == meta["cargo"])]
    matched = g.IL_SMILES.isin(m.IL_SMILES)
    allp = (n * (n - 1)) / 2; kp = k * (k - 1) / 2
    xv, yv = m.value_vitro.values, m.value_vivo.values
    c = d = tv = 0
    for i in range(k):
        for j in range(i + 1, k):
            a, b = np.sign(xv[i] - xv[j]), np.sign(yv[i] - yv[j])
            if a == 0: continue
            if b == 0: tv += 1
            elif a == b: c += 1
            else: d += 1
    vt_ties = g.value.value_counts(); orderable = allp - (vt_ties * (vt_ties - 1) / 2).sum()
    known = c + d + tv
    lo = (c + .5 * tv) / orderable; hi = (c + .5 * tv + (orderable - known)) / orderable
    rows.append(dict(**{kk: meta[kk] for kk in ("vitro_block", "vivo_block", "cargo", "lab", "pmid_vitro")}, n_vitro_block=n, matched=k, selected_share=k / n,
                     known_share_orderable=known / orderable if orderable else np.nan, bound_lo=lo, bound_hi=hi,
                     sel_gap_pct=float(g.pct[matched].median() - g.pct[~matched].median()) if (~matched).any() else np.nan,
                     rho=ec.spearman(xv, yv, 5), matched_mean_pct=float(g.pct[matched].mean())))
B = pd.DataFrame(rows); B.to_csv(os.path.join(ec.RES, "e08_pair_bounds.csv"), index=False)
Bm = B[B.matched >= 5]
per = Bm.groupby("pmid_vitro").agg(sel=("selected_share", "median"), known=("known_share_orderable", "median"), lo=("bound_lo", "median"), hi=("bound_hi", "median"), gap=("sel_gap_pct", "median"), nsel=("matched", "median"))
out["pair_bounds"] = dict(pairs=len(Bm), publications=len(per), median_selected_share=float(per.sel.median()), median_known_share=float(per.known.median()),
                          median_lower=float(per.lo.median()), median_upper=float(per.hi.median()), median_selection_gap_pct=float(per.gap.median()),
                          pubs_gap_pos=int((per.gap > 0).sum()), pubs_with_unmatched=int(per.gap.notna().sum()), pubs_selected_share_lt_10pct=int((per.sel < .1).sum()))
per.to_csv(os.path.join(ec.RES, "e08_pub_bounds.csv"))
# (c) range restriction simulation
rng = np.random.default_rng(0)
sims = []
Pm = [(m, mm) for m, mm in P if m["n"] >= 5]
for r_true in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95):
    obs = []
    for meta, m in Pm:
        n = meta["n_vitro_block"]; k = meta["n"]
        # observed selection: ranks of the matched in the full vitro block
        g = vt[(vt.eblock == meta["vitro_block"]) & (vt.cargo == meta["cargo"])]
        sel_pct = np.sort(g.pct[g.IL_SMILES.isin(m.IL_SMILES)].values)
        idx = np.clip((sel_pct * n).astype(int), 0, n - 1)
        vals = []
        for _ in range(100):
            x = rng.standard_normal(n); y = r_true * x + np.sqrt(1 - r_true ** 2) * rng.standard_normal(n)
            o = np.argsort(x); pick = o[idx]
            vals.append(stats.spearmanr(x[pick], y[pick])[0])
        obs.append(np.nanmean(vals))
    sims.append(dict(true_rho=r_true, expected_obs_rho_median_over_pairs=float(np.median(obs)), expected_obs_rho_mean=float(np.mean(obs)), pairs=len(obs)))
out["range_restriction_sim"] = sims
json.dump(out, open(os.path.join(ec.RES, "e08_bounds.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
