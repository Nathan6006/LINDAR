"""Reduced context: group the 27 Model_type_* and 4 Cargo_type_* one-hots into coarse BIOLOGICAL classes (fixed a priori from the cell/cargo identity, before any result was seen;
nothing is fitted or chosen on the data). rep suffix `_gc` = drop the 31 one-hots and append the group columns below (6 lineage groups + primary flag + 3 cargo groups = 10 columns;
a row sums the one-hots of its members, so an experiment's rows with several cell types keep that information at group level).
Lineage rule: tissue/lineage first; a cancer line that is not immune or liver goes to 'tumour_other'; liver lines/cells (HepG2, primary hepatocyte) to 'liver'; 'primary' is a separate flag
because primary cells behave unlike lines."""
import numpy as np
MODEL_GROUPS = {
    "ctx_immune": ["BMDC", "BMDC_mouse_primary", "DC2.4", "RAW264.7", "THP-1", "Jurkat", "Ramos", "human_T_lymphocyte_primary"],
    "ctx_tumour_other": ["4T1", "A549", "B16F10", "HeLa", "IGROV1", "MC38", "PC3", "Neuro2a"],
    "ctx_liver": ["HepG2", "mouse_hepatocyte_primary"],
    "ctx_barrier_endothelial": ["ARPE-19", "BEAS-2B", "HBE", "HBEC_ALI", "HUVEC", "BeWo_b30"],
    "ctx_mesenchymal": ["C2C12", "NIH-3T3", "mouse_chondrocyte_primary"],
    "ctx_other_transformed": ["HEK293T", "INS-1E"],
}
PRIMARY = ["BMDC", "BMDC_mouse_primary", "HBEC_ALI", "human_T_lymphocyte_primary", "mouse_chondrocyte_primary", "mouse_hepatocyte_primary"]
CARGO_GROUPS = {"cargo_luciferase": ["FLuc"], "cargo_fluorescent": ["GFP"], "cargo_other_unspecified": ["S100P", "reporter_unspecified"]}
GC_NAMES = list(MODEL_GROUPS) + ["ctx_primary"] + list(CARGO_GROUPS)

def onehot_idx(hand_names, prefix):
    return [i for i, n in enumerate(hand_names) if str(n).startswith(prefix)]

def group_columns(hand, hand_names):
    """(n, 10) grouped context columns from the hand block; asserts the mapping covers every one-hot exactly once."""
    hn = [str(n) for n in hand_names]; cols = []
    mi = {n[len("Model_type_"):]: i for i, n in enumerate(hn) if n.startswith("Model_type_")}
    ci = {n[len("Cargo_type_"):]: i for i, n in enumerate(hn) if n.startswith("Cargo_type_")}
    mem = [m for g in MODEL_GROUPS.values() for m in g]; cm = [m for g in CARGO_GROUPS.values() for m in g]
    assert len(mem) == len(set(mem)) and len(cm) == len(set(cm))
    assert set(mi) <= set(mem), ("one-hot without a group", set(mi) - set(mem))     # LIVE fork: a group member absent from the data is allowed (corpus changes), an uncovered one-hot is not
    assert set(ci) <= set(cm), ("one-hot without a group", set(ci) - set(cm))
    for g in MODEL_GROUPS.values(): cols.append(hand[:, [mi[m] for m in g if m in mi]].sum(1))
    cols.append(hand[:, [mi[m] for m in PRIMARY if m in mi]].sum(1))
    for g in CARGO_GROUPS.values(): cols.append(hand[:, [ci[m] for m in g if m in ci]].sum(1))
    return np.stack(cols, 1).astype(np.float32)
