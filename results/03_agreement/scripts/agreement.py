"""Section 3 (agreement between experiments, noise reference points, in vitro vs in vivo) on the LIVE corpus.
python3 -I results/03_agreement/scripts/agreement.py  ->  results/03_agreement/outputs/agreement.json (+ pairs.csv, ivv_pairs.csv)
Inputs: data/data_vitro.csv, data/data_vivo.csv, inputs/replicate_values_long.csv (replicate-level values read from the source publications),
inputs/ac2025_phase_repeats.json (repeated compositions across the two AC_2025 preparation phases).
The paired-assay functions are in a66_paired_assay_transfer.py and are fed the live tables.
"""
import hashlib, itertools, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "outputs"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
res = {"corpus_sha256": {a: hashlib.sha256((ROOT / "data" / f"data_{a}.csv").read_bytes()).hexdigest() for a in ("vitro", "vivo")}}

# ---------------------------------------------------------------- A. shared-lipid agreement between in vitro experiments
BENCH = re.compile(r"mc3|sm.?102|alc.?0315", re.I)
v = pd.read_csv(ROOT / "data" / "data_vitro.csv", low_memory=False, usecols=["Experiment_ID", "IL_name", "IL_SMILES", "Experiment_value", "lab", "Model_type"])
lab = v.groupby("Experiment_ID").lab.first()
w = v[~v.IL_name.astype(str).str.contains(BENCH) & v.Experiment_value.notna()]
g = w.groupby(["Experiment_ID", "IL_SMILES"]).Experiment_value.mean()                   # one value per lipid per experiment
by = {e: d.droplevel(0) for e, d in g.groupby(level=0)}
cells = w.groupby("Experiment_ID").Model_type.agg(lambda s: "|".join(sorted(set(s))))
rows = []
for a, b in itertools.combinations(sorted(by), 2):
    sh = by[a].index.intersection(by[b].index)
    if len(sh) < 3: continue
    x, y = by[a][sh].values, by[b][sh].values
    rho = stats.spearmanr(x, y)[0] if np.ptp(x) and np.ptp(y) else np.nan
    rows.append(dict(exp_a=a, exp_b=b, n_shared=len(sh), spearman=rho, kendall=stats.kendalltau(x, y)[0] if np.isfinite(rho) else np.nan,
                     same_lab=bool(lab[a] == lab[b]), lab_a=lab[a], lab_b=lab[b], cells_a=cells[a], cells_b=cells[b]))
P = pd.DataFrame(rows); P.to_csv(OUT / "pairs.csv", index=False)
cx, sl = P[~P.same_lab], P[P.same_lab]
mw = stats.mannwhitneyu(cx.spearman, sl.spearman, alternative="two-sided")
top2 = cx.n_shared.sort_values(ascending=False).head(2).sum() / cx.n_shared.sum()
res["shared_lipid"] = {"n_in_vitro_experiments": int(v.Experiment_ID.nunique()), "n_pairs": len(P),
    "cross_lab": {"pairs": len(cx), "comparisons": int(cx.n_shared.sum()), "median_rho": float(cx.spearman.median())},
    "same_lab": {"pairs": len(sl), "comparisons": int(sl.n_shared.sum()), "median_rho": float(sl.spearman.median())},
    "mannwhitney_U": float(mw.statistic), "mannwhitney_P": float(mw.pvalue), "cross_lab_two_largest_pairs_share": float(top2),
    "cross_lab_same_cell_pairs": [[r.exp_a, r.exp_b, r.cells_a] for r in cx.itertuples() if r.cells_a == r.cells_b]}

# ---------------------------------------------------------------- B. noise reference points
L = pd.read_csv(HERE.parent / "inputs" / "replicate_values_long.csv")
sets, rhos = {}, []
for (e, c), gg in L[(L.replicate_level == "within_run") & (L.replicate_unit == "well")].groupby(["Experiment_ID", "condition"]):
    W = gg.pivot_table(index="Formulation_ID", columns="replicate_index", values="value")
    r = [stats.spearmanr(W[i], W[j], nan_policy="omit")[0] for i, j in itertools.combinations(W.columns, 2)]   # pairwise-complete
    sets[f"{e} | {c}"] = {"formulations": int(len(W)), "replicate_columns": int(W.shape[1]), "mean_rho": float(np.mean(r)), "min_rho": float(np.min(r)), "max_rho": float(np.max(r))}
    rhos.append(float(np.mean(r)))
ac = json.load(open(HERE.parent / "inputs" / "ac2025_phase_repeats.json"))["_phase_repeats"]
lab2 = {}
for cell in ("B16F10", "DC2.4"):
    pr = [p["labels"][cell] for p in ac["pairs"] if p["labels"].get(cell) and len(p["labels"][cell]) == 2 and None not in p["labels"][cell]]
    lab2[cell] = {"n_pairs": len(pr), "rho": float(stats.spearmanr([a for a, _ in pr], [b for _, b in pr])[0])}
res["noise"] = {"within_run_well_sets": sets, "within_run_mean_rho": float(np.mean(rhos)), "within_run_min": float(min(rhos)), "within_run_max": float(max(rhos)),
    "between_run_AC_2025": {"n_repeated_compositions": ac["n_repeated_compositions"], "by_cell_line": lab2, "mean_rho": float(np.mean([x["rho"] for x in lab2.values()]))},
    "experiments_with_replicate_level_data": sorted(set(L[L.replicate_level == "within_run"].Experiment_ID) | {"RG_2023", "DZ_2021"}),
    "replicate_experiments_entering_a_shared_pair": sorted((set(L.Experiment_ID) | {"RG_2023", "DZ_2021"}) & (set(P.exp_a) | set(P.exp_b)) - {"YX_2026_2"})}

# ---------------------------------------------------------------- C. in vitro vs in vivo, same publication (a66 functions, live input)
import a66_paired_assay_transfer as a66
cols = a66.USECOLS
data = {}
for arm in ("vitro", "vivo"):
    d = pd.read_csv(ROOT / "data" / f"data_{arm}.csv", dtype=str, keep_default_na=False, usecols=cols)
    for c in d: d[c] = d[c].str.strip()
    data[arm] = d
vi, vo = a66.prepare(data["vitro"]), a66.prepare(data["vivo"])
modes = {"lipid_and_cargo": (a66.CORE, None, False)}
rows = []
for p in sorted(set(vi[a66.PAPER]) & set(vo[a66.PAPER])):
    rows += a66.pair_blocks(p, vi[vi[a66.PAPER].eq(p)], vo[vo[a66.PAPER].eq(p)], modes)["lipid_and_cargo"]
T = pd.DataFrame(rows); T["labs"] = T.labs.map(lambda s: ";".join(sorted(s))); T.to_csv(OUT / "ivv_pairs.csv", index=False)
T5 = T[T.n_matched.ge(5)].copy(); T5["labs"] = T5.labs.map(lambda s: set(s.split(";")) if s else set())
S = a66.summarize(T5)
res["in_vitro_vs_in_vivo"] = {"both_arm_publications_raw": len(set(data["vitro"][a66.PAPER]) & set(data["vivo"][a66.PAPER])),
    "assay_cargo_pairs": S["assay_cargo_pairs"], "publications": S["publications"], "pairs_with_rho": S["pairs_with_rho"], "publications_with_rho": S["publications_with_rho"],
    "per_publication_median_rho": S["rho"], "concordant_share_orderable": S["concordant_share_orderable"], "selected_rank_gap": S["selected_rank_gap"],
    "largest_publication_pair_share": S["largest_publication_pair_share"], "largest_publication_item_membership_share": S["largest_publication_item_membership_share"]}
json.dump(res, open(OUT / "agreement.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
