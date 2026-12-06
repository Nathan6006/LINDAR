"""Audit within-publication rank agreement between in vitro and in vivo assays."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_helpers import COMPOSITION, PREPARATION, SMILES, finite

PAPER = "Publication_PMID"
BLOCK = [
    "Experiment_ID", "Model", "Model_type", "Model_target", "Route_of_administration",
    "Experiment_method", "Experiment_batching", "Dose_ug_nucleicacid",
    "value_normalization_unit",
]
CARGO = ["Cargo", "Cargo_type"]
VALUE = "Experiment_value"
CORE = [SMILES, *CARGO]
RECIPE = [*CORE, *(field for pair in COMPOSITION for field in pair if field)]
PROCESS = [*PREPARATION, "source_phase", "IL_to_nucleicacid_massratio",
           "IL_to_nucleicacid_chargeratio"]
CAVEATS = ["value_is_bound", "value_basis_caveat", "structure_assumed",
           "positional_ambiguity", "confidence"]
USECOLS = [PAPER, *BLOCK, *RECIPE, *PROCESS, *CAVEATS, VALUE, "lab"]
MINIMUMS = (1, 3, 5, 8, 10, 20)


def prepare(rows):
    data = rows.assign(**{VALUE: finite(rows[VALUE])}).dropna(subset=[VALUE]).copy()
    data = data[
        data[[PAPER, *CORE, "Experiment_method", "value_normalization_unit"]].ne("").all(axis=1)
        & data.Experiment_ID.ne("BL_2023b")
        & data.value_normalization_unit.ne("source_file")
    ].copy()
    for col in CARGO:
        data[col] = data[col].str.casefold()
    dose = "Dose_ug_nucleicacid"
    data[dose] = finite(data[dose])
    for name, ratio in COMPOSITION:
        data[ratio] = finite(data[ratio])
        if name:
            data[name] = data[name].str.casefold()
    for field in PREPARATION:
        data[field] = data[field].str.casefold()
    data["aqueous_organic_ratio"] = finite(data["aqueous_organic_ratio"])
    data["lab"] = data["lab"].replace("", np.nan)
    return data


def known_recipes(data, infer_absent_fifth):
    base = [ratio for _, ratio in COMPOSITION[:4]]
    fifth_name, fifth_ratio = COMPOSITION[-1]
    data = data.copy()
    if infer_absent_fifth:
        complete = data[fifth_name].eq("") & data[fifth_ratio].isna()
        sums = data[base].sum(axis=1, min_count=4)
        data.loc[complete & (sums - 100).abs().le(1e-6), fifth_ratio] = 0
    for name, ratio in COMPOSITION:
        if name:
            data.loc[data[ratio].eq(0), name] = "<documented or inferred zero>"
            data.loc[data[name].eq(""), name] = np.nan
    ratios = [ratio for _, ratio in COMPOSITION]
    data = data.dropna(subset=RECIPE)
    return data[data[ratios].ge(0).all(axis=1) & data[base[0]].gt(0)]


def assay_blocks(data):
    return dict(tuple(data.groupby(BLOCK, dropna=False, sort=True)))


def measurements(data, key, require_one_recipe=False):
    # Native values are only aggregated inside the same recorded assay block.
    table = (data.groupby(key, as_index=False)[VALUE].median()
             .sort_values(SMILES, kind="stable"))
    if require_one_recipe:
        table = table[~table.duplicated(CORE, keep=False)]
    return table


def sign_pairs(x):
    return np.sign(x[:, None] - x[None, :])[np.triu_indices(len(x), k=1)]


def orderable_pairs(values):
    ties = values.value_counts()
    return int((len(values) * (len(values) - 1) - (ties * (ties - 1)).sum()) // 2)


def score(paired):
    x, y = paired[f"{VALUE}_vitro"].to_numpy(), paired[f"{VALUE}_vivo"].to_numpy()
    sx, sy = sign_pairs(x), sign_pairs(y)
    joint = (sx != 0) & (sy != 0)
    concordant = int(np.count_nonzero(joint & (sx == sy)))
    discordant = int(np.count_nonzero(joint & (sx != sy)))
    orderable = concordant + discordant
    # Midranks define top-fifth membership even when ties straddle the cut.
    # The product of observed margins is the conditional permutation mean.
    high_x = pd.Series(x).rank(pct=True).gt(.8).to_numpy()
    high_y = pd.Series(y).rank(pct=True).gt(.8).to_numpy()
    rho = float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None
    tau = float(kendalltau(x, y).statistic) if rho is not None else None
    return {
        "n_matched": len(x), "rho": rho, "tau_b": tau,
        "all_pairs": len(sx), "jointly_orderable_pairs": orderable,
        "orderable_share": orderable / len(sx) if len(sx) else None,
        "concordant_pairs": concordant, "discordant_pairs": discordant,
        "concordant_share_orderable": concordant / orderable if orderable else None,
        "double_top_observed": float((high_x & high_y).mean()),
        "double_top_null": float(high_x.mean() * high_y.mean()),
        "orderable_invitro_vivo_tied": int(np.count_nonzero((sx != 0) & (sy == 0))),
    }


def ascertainment(full, matched, key, estimated):
    # Restrict denominators to the cargo represented in the match, standardizing
    # neither arm nor pooling scores across cargo or other assay blocks.
    cargo = matched[CARGO].drop_duplicates()
    full = full.merge(cargo, on=CARGO, validate="many_to_one")
    selected = full[key].merge(
        matched[key].assign(selected=True), how="left", on=key, validate="one_to_one",
    ).selected.notna()
    ranks = full[VALUE].rank(pct=True)
    total = orderable_pairs(full[VALUE])
    resolved = estimated["jointly_orderable_pairs"] + estimated["orderable_invitro_vivo_tied"]
    # Half credit for observed animal ties. Unknown pairs can earn 0 through 1.
    credit = estimated["concordant_pairs"] + .5 * estimated["orderable_invitro_vivo_tied"]
    if not (len(matched) == selected.sum() and 0 <= credit <= resolved <= total):
        raise ValueError("Selected measurements do not form a subset of the in vitro block")
    return {
        "full_invitro_items": len(full), "selected_share": float(selected.mean()),
        "known_share_invitro_orderable_pairs": resolved / total if total else None,
        "full_invitro_agreement_lower": credit / total if total else None,
        "full_invitro_agreement_upper": (credit + total - resolved) / total if total else None,
        "selected_rank_gap": (float(ranks[selected].median() - ranks[~selected].median())
                              if (~selected).any() else None),
    }


def pair_blocks(paper, left, right, modes):
    rows = {mode: [] for mode in modes}
    for labels_x, vitro in assay_blocks(left).items():
        for labels_y, vivo in assay_blocks(right).items():
            for mode, (key, recipe_filter, unique_recipe) in modes.items():
                x = vitro if recipe_filter is None else recipe_filter(vitro)
                y = vivo if recipe_filter is None else recipe_filter(vivo)
                x = measurements(x, key, unique_recipe)
                y = measurements(y, key, unique_recipe)
                if x.empty or y.empty:
                    continue
                paired = x.merge(y, on=key, suffixes=("_vitro", "_vivo"), validate="one_to_one")
                if len(paired) == 0:
                    continue
                # Core includes the cargo, but one lipid must earn one vote per
                # comparison. Each block pair is separated into cargo pairs.
                for _, s in paired.groupby(CARGO):
                    block_result = {
                        "paper": paper, "labs": set(vitro.lab.dropna()) | set(vivo.lab.dropna()),
                        "same_method": labels_x[BLOCK.index("Experiment_method")]
                        == labels_y[BLOCK.index("Experiment_method")],
                        "both_doses_numeric": pd.notna(labels_x[BLOCK.index("Dose_ug_nucleicacid")])
                        and pd.notna(labels_y[BLOCK.index("Dose_ug_nucleicacid")]),
                        "ambiguous_recipe_items": int(s.duplicated(CORE, keep=False).sum()),
                        **score(s),
                    }
                    if not block_result["ambiguous_recipe_items"]:
                        same_cargo = x.merge(s[CARGO].drop_duplicates(), on=CARGO, validate="many_to_one")
                        if not same_cargo.duplicated(CORE).any():
                            block_result.update(ascertainment(x, s, key, block_result))
                    if mode == "base_recipe_unique":
                        # Remeasure the loose definition on the same items and
                        # block. A tier-to-tier median would also change the cases.
                        loose = (measurements(vitro, CORE).merge(
                            measurements(vivo, CORE), on=CORE, suffixes=("_vitro", "_vivo"),
                            validate="one_to_one",
                        ).merge(s[CORE], on=CORE, validate="one_to_one"))
                        block_result["same_items_loose_rho"] = score(loose)["rho"]
                    rows[mode].append(block_result)
    return rows


def stats_by_paper(table, col):
    if col not in table:
        return None
    estimates = table.groupby("paper")[col].median().dropna()
    if estimates.empty:
        return None
    vals = estimates.to_numpy(dtype=float)
    leave_one_out = [float(np.median(np.delete(vals, i))) for i in range(len(vals))] if len(vals) > 1 else []
    return {
        "papers": len(vals), "median": float(np.median(vals)),
        "range": [float(min(vals)), float(max(vals))],
        "positive": int(np.count_nonzero(vals > 0)),
        "leave_one_publication_out_range": [min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
    }


def summarize(table):
    if not len(table):
        return {"assay_cargo_pairs": 0, "publications": 0}
    rr = table.dropna(subset=["rho"])
    metrics = (
        "rho", "tau_b", "orderable_share", "concordant_share_orderable", "excess_double_top",
        "selected_share", "selected_rank_gap", "known_share_invitro_orderable_pairs",
        "full_invitro_agreement_lower", "full_invitro_agreement_upper",
    )
    return {
        "assay_cargo_pairs": len(table), "publications": int(table.paper.nunique()),
        "pairs_with_rho": len(rr), "publications_with_rho": int(rr.paper.nunique()),
        "recorded_labs": len(set().union(*table.labs)),
        "item_memberships": int(table.n_matched.sum()),
        "largest_publication_pair_share": float(table.paper.value_counts().iloc[0] / len(table)),
        "largest_publication_item_membership_share": float(
            table.groupby("paper").n_matched.sum().max() / table.n_matched.sum()),
        "median_assay_cargo_pair_rho": float(rr.rho.median()) if len(rr) else None,
        "pairs_with_ambiguous_recipe_lipid": int(table.ambiguous_recipe_items.gt(0).sum()),
        **{col: stats_by_paper(table, col) for col in metrics},
    }


def compare(left, right, modes):
    any_both = sorted(set(left[PAPER]) & set(right[PAPER]))
    rows = {mode: [] for mode in modes}
    for p in any_both:
        for mode, values in pair_blocks(
                p, left[left[PAPER].eq(p)], right[right[PAPER].eq(p)], modes).items():
            rows[mode].extend(values)
    out = {}
    for mode, values in rows.items():
        d = pd.DataFrame(values)
        out[mode] = {"by_minimum": {}}
        if not len(d):
            out[mode]["by_minimum"] = {str(n): summarize(d) for n in MINIMUMS}
            continue
        d["excess_double_top"] = d.double_top_observed - d.double_top_null
        for n in MINIMUMS:
            out[mode]["by_minimum"][str(n)] = summarize(d[d.n_matched.ge(n)])
        at_least_five = d[d.n_matched.ge(5)]
        out[mode]["minimum_5_same_method"] = summarize(at_least_five[at_least_five.same_method])
        out[mode]["minimum_5_both_doses_numeric"] = summarize(
            at_least_five[at_least_five.both_doses_numeric]
        )
        if mode == "base_recipe_unique":
            b = at_least_five.dropna(subset=["rho", "same_items_loose_rho"]).copy()
            b["paired_rho_change"] = b.rho - b.same_items_loose_rho
            out[mode]["same_item_fixed_cohort_rho"] = {
                "assay_cargo_pairs": len(b), "matched_recipe": stats_by_paper(b, "rho"),
                "lipid_only": stats_by_paper(b, "same_items_loose_rho"),
                "matched_minus_loose": stats_by_paper(b, "paired_rho_change"),
                "assay_cargo_pairs_with_changed_rho": int(b.paired_rho_change.abs().gt(1e-12).sum()),
            }
    return out


def preparation_known(rows):
    rows = known_recipes(rows, True)
    return rows.dropna(subset=PREPARATION).loc[rows[list(PREPARATION)].ne("").all(axis=1)]
