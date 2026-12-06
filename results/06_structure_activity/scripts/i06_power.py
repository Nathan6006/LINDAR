"""I06: library-design power table from the corpus's own variance components.
Estimand: delta = mean z of chemotype A minus chemotype B (z = within-experiment z of log10 readout, i.e. block-z units).
Variance components (all measured here, vitro and vivo separately):
  s2_obs   : pooled within-family variance of lipid-mean values (family = Butina 0.7 cluster with >=3 lipids in the block; blocks >= 20 lipids)
  sig2_rep : measurement variance of ONE measurement = (c06_noise.json sd_within)^2 (replicate cells of the same lipid, same block, same recipe)
  nrep_obs : mean rows per (block, lipid) in those blocks (so s2_true = s2_obs - sig2_rep / nrep_obs, floored at 0)
  tau2     : between-LAB variance of a chemotype contrast, from DL on lab-level standardized differences (d = mean diff / block SD)
             for (i) binary feature contrasts (amine count >=3, ester, branched tail, C=C, hydroxyl, ring amine, long tail) and
             (ii) each structural class_c vs all other lipids in the block, restricted to contrasts seen in >=3 labs.
Design: each of L labs measures m lipids of each chemotype (single block per lab), each lipid r times:
  var(lab contrast) = 2 (s2_true + sig2_rep / r) / m ;  var(pooled) = (var_lab + tau2) / L  (generalising to a new lab)
                      var(single lab, internal comparison only) = var_lab
  MDE(80% power, two-sided alpha=.05) = (1.96 + 0.8416) * sqrt(var).   Monte-Carlo check in the script (power ~0.80).
Outputs outputs/cache/i06_*.csv|json"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import i_common as C, p3meta

ZZ = stats.norm.isf(0.025) + stats.norm.isf(0.2)
noise = json.load(open(os.path.join(C.R, "c06_noise.json")))
d = C.attach_families(C.all_rows())
ft = p3meta.feat_table()
lb = C.lipid_block(d, keep=("cl07", "class_c"))
nr = d.groupby(["arm", "block", "IL_SMILES"]).size().rename("nr").reset_index()
lb = lb.merge(nr, on=["arm", "block", "IL_SMILES"]).merge(ft, on="IL_SMILES", how="left", suffixes=("", "_f"))
lb = lb[lb.n_blk >= 20]
OUT = {}
comp = {}
for arm in ("vitro", "vivo"):
    x = lb[lb.arm == arm]
    sd_between = x.groupby("block").value.std()
    # pooled within cluster variance
    vs, ws = [], []
    for (b, c), g in x.groupby(["block", "cl07"]):
        if len(g) >= 3:
            vs.append(g.value.var(ddof=1)); ws.append(len(g) - 1)
    s2_obs = float(np.average(vs, weights=ws))
    sig = noise[arm]["all"]["sd_within"]
    nrep = float(x.nr.mean())
    comp[arm] = dict(n_blocks=int(x.block.nunique()), n_lipid_blocks=len(x), sd_lipid_between_block_median=float(sd_between.median()), sd_lipid_between_block_q25=float(sd_between.quantile(.25)),
                     sd_lipid_between_block_q75=float(sd_between.quantile(.75)), s2_obs_within_cl07=s2_obs, sd_within_cl07=float(np.sqrt(s2_obs)), n_within_cells=len(vs),
                     sd_measurement=sig, sd_replicate_diff=noise[arm]["all"]["sd_diff_z"], nrep_obs=nrep, s2_true=max(0.0, s2_obs - sig ** 2 / nrep))
OUT["components"] = comp

# ---- tau of chemotype contrasts (lab-level standardized difference) ----
def splits(x):
    s = {}
    s["amine_count>=3 vs <=2"] = x.n_basic_N >= 3
    s["has_ester vs none"] = x.n_ester >= 1
    s["branched_tail vs not"] = (x.tail_branched == 1)
    s["tail_C=C vs saturated"] = x.tail_dbl_total > 0
    s["has_hydroxyl vs none"] = x.n_hydroxyl >= 1
    s["ring_amine vs acyclic"] = x.is_cyclic_amine_head == 1
    s["tail_total_C>=median vs <"] = x.tail_total_C >= x.tail_total_C.median()
    s["n_tail_arms6>=3 vs <=2"] = x.n_tail_arms6 >= 3
    return s
rows = []
for arm in ("vitro", "vivo"):
    x = lb[lb.arm == arm]
    for b, g in x.groupby("block"):
        sd = g.value.std()
        sp = splits(g)
        for k, m in sp.items():
            if m.sum() >= 5 and (~m).sum() >= 5 and sd > 0:
                rows.append(dict(arm=arm, contrast=k, kind="feature", block=b, lab=g.lab.iloc[0], exp=g.exp.iloc[0], n1=int(m.sum()), n0=int((~m).sum()),
                                 delta=g.value[m].mean() - g.value[~m].mean(), d=(g.value[m].mean() - g.value[~m].mean()) / sd,
                                 var_delta=sd ** 2 * (1 / m.sum() + 1 / (~m).sum())))
        for c, gc in g.groupby("class_c"):
            m = g.class_c == c
            if m.sum() >= 5 and (~m).sum() >= 5 and sd > 0:
                rows.append(dict(arm=arm, contrast=c + " vs rest", kind="class", block=b, lab=g.lab.iloc[0], exp=g.exp.iloc[0], n1=int(m.sum()), n0=int((~m).sum()),
                                 delta=g.value[m].mean() - g.value[~m].mean(), d=(g.value[m].mean() - g.value[~m].mean()) / sd,
                                 var_delta=sd ** 2 * (1 / m.sum() + 1 / (~m).sum())))
bl = pd.DataFrame(rows)
bl.to_csv(os.path.join(C.R, "i06_contrast_blocks.csv.gz"), index=False, compression="gzip")
res = []
for (arm, k, kind), g in bl.groupby(["arm", "contrast", "kind"]):
    # experiment-level first (collapse cell lines), then lab
    e = g.groupby(["lab", "exp"]).agg(delta=("delta", "mean"), v=("var_delta", lambda s: s.mean() / len(s))).reset_index()
    lab = e.groupby("lab").agg(delta=("delta", "mean"), v=("v", lambda s: s.sum() / len(s) ** 2), nexp=("exp", "size"))
    if len(lab) < 3: continue
    mu, se, tau2, I2 = C.re_pool(lab.delta.values, lab.v.values)
    res.append(dict(arm=arm, contrast=k, kind=kind, n_labs=len(lab), n_exps=int(lab.nexp.sum()), pooled_delta=mu, se=se, tau=np.sqrt(tau2), I2=I2,
                    labs_pos=int((lab.delta > 0).sum()), labs_neg=int((lab.delta < 0).sum()), lab_delta_sd=float(lab.delta.std(ddof=1)),
                    median_abs_lab_delta=float(lab.delta.abs().median())))
tau = pd.DataFrame(res)
tau.to_csv(os.path.join(C.R, "i06_tau_contrasts.csv"), index=False)
for arm in ("vitro", "vivo"):
    t = tau[tau.arm == arm]
    OUT.setdefault("tau", {})[arm] = dict(n_contrasts=len(t), tau_median=float(t.tau.median()), tau_q25=float(t.tau.quantile(.25)), tau_q75=float(t.tau.quantile(.75)),
                                          tau_max=float(t.tau.max()), tau_class_median=float(t[t.kind == "class"].tau.median()) if (t.kind == "class").any() else None,
                                          tau_feature_median=float(t[t.kind == "feature"].tau.median()) if (t.kind == "feature").any() else None,
                                          n_labs_median=float(t.n_labs.median()), lab_delta_sd_median=float(t.lab_delta_sd.median()))

# ---- power grids ----
def var_lab(arm, m, r=1, tau_scenario=None):
    c = comp[arm]
    return 2 * (c["s2_true"] + c["sd_measurement"] ** 2 / r) / m

Ms = [5, 10, 20, 40, 80, 160, 320]; Ls = [1, 2, 3, 5, 8, 12, 20]
rows = []
for arm in ("vitro", "vivo"):
    tmed = OUT["tau"][arm]["tau_median"]; tq75 = OUT["tau"][arm]["tau_q75"]
    for tname, tv in (("tau0", 0.0), ("tau_median", tmed), ("tau_q75", tq75)):
        for r in (1, 3):
            for m in Ms:
                for L in Ls:
                    v = (var_lab(arm, m, r) + tv ** 2) / L
                    rows.append(dict(arm=arm, tau_scenario=tname, tau=tv, r_replicates=r, m_per_chemotype_per_lab=m, n_labs=L, mde_delta_z=ZZ * np.sqrt(v)))
pw = pd.DataFrame(rows); pw.to_csv(os.path.join(C.R, "i06_mde_grid.csv"), index=False)
# required m for target delta
rq = []
for arm in ("vitro", "vivo"):
    c = comp[arm]
    for tname, tv in (("tau0", 0.0), ("tau_median", OUT["tau"][arm]["tau_median"]), ("tau_q75", OUT["tau"][arm]["tau_q75"])):
        for r in (1, 3):
            for dl in (0.1, 0.2, 0.3, 0.5, 0.8):
                for L in Ls:
                    room = L * dl ** 2 / ZZ ** 2 - tv ** 2
                    m = 2 * (c["s2_true"] + c["sd_measurement"] ** 2 / r) / room if room > 0 else np.inf
                    rq.append(dict(arm=arm, tau_scenario=tname, tau=tv, r_replicates=r, delta=dl, n_labs=L, m_required_per_chemotype_per_lab=m,
                                   labs_needed_if_m_infinite=(ZZ * tv / dl) ** 2))
pd.DataFrame(rq).to_csv(os.path.join(C.R, "i06_required_m.csv"), index=False)
# Monte-Carlo check of the closed form
rng = np.random.default_rng(1)
mc = []
for arm in ("vitro", "vivo"):
    for (m, L, r) in ((20, 5, 1), (40, 3, 1), (80, 8, 3)):
        tv = OUT["tau"][arm]["tau_median"]; v = (var_lab(arm, m, r) + tv ** 2) / L
        dl = ZZ * np.sqrt(v)
        hits = 0; N = 4000
        sdl = np.sqrt(var_lab(arm, m, r))
        for _ in range(N):
            est = dl + rng.normal(0, tv, L) + rng.normal(0, sdl, L)      # lab contrasts
            sev = est.mean(); se = np.sqrt((var_lab(arm, m, r) + tv ** 2) / L)
            hits += abs(sev / se) > 1.96
        mc.append(dict(arm=arm, m=m, L=L, r=r, delta_at_mde=dl, mc_power=hits / N))
pd.DataFrame(mc).to_csv(os.path.join(C.R, "i06_mc_check.csv"), index=False)
json.dump(OUT, open(os.path.join(C.R, "i06_summary.json"), "w"), indent=1)
print(json.dumps(OUT, indent=1)); print(pd.DataFrame(mc)); print(tau.round(3).to_string())
