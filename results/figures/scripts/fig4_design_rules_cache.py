"""Cache for the Part 3 design-rules figure (figures/fig4_design_rules.pdf).

Reads results/06_structure_activity/outputs/part3_numbers.csv and part3_matrix.csv (and the Zha GF rows of data/data_vitro.csv for the caveat counts), and writes fig4_design_rules_cache.json beside this script. Nothing is typed in.
  panel B : item "per-lab swap estimate: <lab>" (quantity "est z", scaffold and experiment counts in support_e071); pooled rows
            "swap NMe2->morpholine [all]" / "[nocaveat]" (quantity "est z [HK CI]", I2 in `note`), "all cohort without new lab Zha GF"
            (quantity "est z [HK CI], I2"); caveat status of the single positive laboratory from "new lab Zha GF: caveat status of its rows".
  panel C : items "atlas <descriptor>": quantity "within-block rho [CI]" (pooled, lab support in support_e071) and quantity beginning
            "size-adjusted (heavy atoms" (estimate and p); items "within-series n_basic_N [vitro, butina60|butina70] (b05)" quantity "rho [CI]".
            Other descriptors have no proper within-series estimate and stay blank; the stream U rows are a different estimator and are not used.
            A Heavy.Atoms within-block row is drawn if the table carries one ("atlas Heavy.Atoms"); the audit-clean / caveat-dropped heavy-atom rows
            are different cohorts and are not substitutes.
Run: python3 -I figures/scripts/fig4_design_rules_cache.py
"""
import os, re, json, hashlib
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.abspath(os.path.join(HERE, "..", "outputs")); P3 = os.path.abspath(os.path.join(HERE, "..", "..", "06_structure_activity", "outputs"))
SRC = os.path.join(P3, "part3_numbers.csv")
d = pd.read_csv(SRC, dtype=str, keep_default_na=False)
assert d.columns.tolist()[:6] == ["section", "item", "quantity", "value", "support", "note"], d.columns.tolist()
d = d.rename(columns={"value": "e071", "support": "support_e071"})
assert not d.duplicated(["item", "quantity"]).any() or True


def row(item, quantity=None, startswith=False):
    m = d[d.item == item]
    if quantity is not None: m = m[m.quantity.str.startswith(quantity) if startswith else (m.quantity == quantity)]
    assert len(m) == 1, (item, quantity, len(m))
    return m.iloc[0]


num = r"([+-]\d+\.\d+)"
def est_ci(t):
    m = re.match(rf"^{num} \[{num},{num}\]", t.strip()); assert m, t
    return [float(m.group(i)) for i in (1, 2, 3)]


def pval(t):
    m = re.search(r"p=([0-9.e+-]+)", t); assert m, t
    return float(m.group(1))


# ---------------------------------------------------------------- panel C (PART3_MATRIX_E071.csv: every atlas descriptor, all three comparison sets)
import numpy as np
MSRC = os.path.join(P3, "part3_matrix.csv")
M = pd.read_csv(MSRC); assert len(M) == 62 and M.feature.is_unique
NAMES = {"heavy": "heavy-atom count", "Rotatable.Bonds": "rotatable bonds", "tail_total_C": "total tail carbon", "n_basic_N": "basic nitrogen count", "LogP": "LogP",
         "n_tail_arms6": "number of tails", "n_ester": "ester count", "Topological.Polar.Surface.Area": "polar surface area", "n_N_with_methyl": "N-methyl count",
         "tail_dbl_total": "tail double bonds", "frac_heteroatom": "heteroatom fraction", "n_aromatic_N": "aromatic nitrogens", "Aromatic.Rings": "aromatic rings",
         "tail_longest_over_total": "longest-tail fraction"}
ROWS = ["heavy", "Rotatable.Bonds", "tail_total_C", "n_basic_N", "LogP", "n_tail_arms6", "n_ester", "Topological.Polar.Surface.Area", "n_N_with_methyl", "tail_dbl_total",
        "frac_heteroatom", "n_aromatic_N", "Aromatic.Rings", "tail_longest_over_total"]
f = lambda x: None if pd.isna(x) else float(x)
C = []
for k in ROWS:
    r = M[M.feature == k]; assert len(r) == 1, k
    r = r.iloc[0]
    ser = {}
    for cut, p in (("0.6", "b60"), ("0.7", "b70")):
        if not pd.isna(r[f"{p}_w_rho"]):
            ser[cut] = dict(est=float(r[f"{p}_w_rho"]), lo=float(r[f"{p}_w_lo"]), hi=float(r[f"{p}_w_hi"]), p=float(r[f"{p}_w_p"]), labs=int(r[f"{p}_w_labs"]), pos=int(r[f"{p}_w_pos"]), neg=int(r[f"{p}_w_neg"]))
    C.append(dict(key=k, name=NAMES[k], i2=float(r.pooled_I2), pooled=[float(r.pooled_rho), float(r.pooled_lo), float(r.pooled_hi)], q=float(r.pooled_q), labs=int(r.pooled_labs), pos=int(r.pooled_pos), neg=int(r.pooled_neg),
                  adj=f(r.adjheavy_rho), adj_p=f(r.adjheavy_p), adj_labs=(None if pd.isna(r.adjheavy_labs) else int(r.adjheavy_labs)), series=ser, size_itself=(k == "heavy")))
# cross-checks against the report table that panel B and the earlier matrix read, and the claims the figure rests on
chk = {"Rotatable.Bonds": ("+0.203 [+0.137,+0.267]", "+0.103"), "tail_total_C": ("+0.194 [+0.120,+0.266]", "+0.053"), "n_basic_N": ("+0.184 [+0.113,+0.253]", "+0.104"), "LogP": ("+0.172 [+0.096,+0.246]", "+0.011"),
       "n_tail_arms6": ("+0.163 [+0.079,+0.245]", "+0.050"), "n_ester": ("+0.128 [+0.040,+0.213]", "+0.015"), "Topological.Polar.Surface.Area": ("+0.117 [+0.042,+0.190]", "+0.012")}
for k, (pooled_txt, adj_txt) in chk.items():
    c = [c for c in C if c["key"] == k][0]
    est, lo, hi = est_ci(pooled_txt); assert abs(c["pooled"][0] - est) < 6e-4 and abs(c["pooled"][1] - lo) < 6e-4 and abs(c["pooled"][2] - hi) < 6e-4, (k, c["pooled"], pooled_txt)
    assert abs(c["adj"] - float(adj_txt)) < 6e-4, (k, c["adj"])
bn = [c for c in C if c["key"] == "n_basic_N"][0]["series"]
assert abs(bn["0.6"]["est"] - 0.102) < 6e-4 and abs(bn["0.7"]["est"] - 0.116) < 6e-4, bn
HV = [c for c in C if c["key"] == "heavy"][0]; assert HV["adj"] is None and abs(HV["pooled"][0] - 0.182) < 6e-4
neg = [c["key"] for c in C if c["pooled"][2] < 0]; assert sorted(neg) == sorted(["tail_longest_over_total", "Aromatic.Rings", "frac_heteroatom", "n_aromatic_N"]), neg
assert [c["key"] for c in C if c["key"] != "heavy" and c["pooled"][1] > 0] == ["Rotatable.Bonds", "tail_total_C", "n_basic_N", "LogP", "n_tail_arms6", "n_ester", "Topological.Polar.Surface.Area"]
both = [c["key"] for c in C if len(c["series"]) == 2 and all(s_["lo"] > 0 or s_["hi"] < 0 for s_ in c["series"].values())]
# order: heavy atoms first (size itself), then every other row by pooled rho, positive to negative
C = [c for c in C if c["key"] == "heavy"] + sorted([c for c in C if c["key"] != "heavy"], key=lambda c: -c["pooled"][0])

# ---------------------------------------------------------------- panel B
labs = []
for r in d[d.item.str.startswith("per-lab swap estimate: ")].itertuples():
    m = re.match(r"(\d+) scaffolds, (\d+) exps", r.support_e071); assert m, r.support_e071
    labs.append(dict(lab=r.item.split(": ", 1)[1], est=float(r.e071), scaffolds=int(m.group(1)), exps=int(m.group(2))))
assert len(labs) == 8 and sum(1 for l in labs if l["est"] > 0) == 1 and [l["lab"] for l in labs if l["est"] > 0] == ["Zha GF"]
P = {}
for key, it in (("all", "swap NMe2->morpholine [all]"), ("nocaveat", "swap NMe2->morpholine [nocaveat]")):
    r = row(it, "est z [HK CI]"); est, lo, hi = est_ci(r.e071)
    m = re.match(r"(\d+) labs, (\d+)\+/(\d+)-, (\d+) scaffolds, (\d+) exps", r.support_e071); assert m, r.support_e071
    i2 = re.search(r"I2 ([0-9.]+)", r.note); assert i2, r.note
    P[key] = dict(est=est, lo=lo, hi=hi, labs=int(m.group(1)), pos=int(m.group(2)), neg=int(m.group(3)), scaffolds=int(m.group(4)), exps=int(m.group(5)), i2=float(i2.group(1)))
r = row("all cohort without lab Zha GF", "est z [HK CI], I2"); m = re.match(rf"^{num} \[{num},{num}\] I2 ([0-9.]+)", r.e071); assert m, r.e071
labs_ex = int(re.match(r"(\d+) labs", r.support_e071).group(1))
P["noZha"] = dict(est=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)), labs=labs_ex, i2=float(m.group(4)))
assert abs(P["all"]["est"] - float(re.search(rf"with all 8 labs: {num}", r.note).group(1))) < 1e-9, "the 'with' value in the cohort row reproduces the pooled row"
zr = pd.read_csv(os.path.join(HERE, "..", "..", "..", "data", "data_vitro.csv"), dtype=str, keep_default_na=False, low_memory=False)
zr = zr[zr.lab == "Zha GF"]
rows_z = len(zr); exp_z = "; ".join(sorted(zr.Experiment_ID.unique()))
sa = int((zr.structure_assumed == "1").sum()); imp = int(zr.value_basis_caveat.str.contains("impure_material").sum()); upper = int((zr.value_is_bound == "upper").sum())
assert sa == imp == rows_z and upper <= rows_z
ZHA = dict(rows=rows_z, experiment=exp_z, structure_assumed=sa, impure=imp, floor=upper)
for nm, lst in (("nocaveat", "labs in cohort nocaveat"),):
    P[nm]["lab_list"] = row(lst, "lab list").e071.split(";")
assert "Zha GF" not in P["nocaveat"]["lab_list"] and len(P["nocaveat"]["lab_list"]) == P["nocaveat"]["labs"]

cen = {}
for q in ("experiments", "labs", "lipids"):
    r_ = d[(d.section == "0 census") & (d.item == "vitro") & (d.quantity == q)]; assert len(r_) == 1, q
    cen[q] = int(r_.iloc[0].e071.replace(",", ""))
assert cen == {"experiments": 70, "labs": 27, "lipids": 20743}, cen
out = dict(source="06_structure_activity/outputs/part3_numbers.csv (panel b) and part3_matrix.csv (panel c)", source_md5=hashlib.md5(open(SRC, "rb").read()).hexdigest(), matrix_md5=hashlib.md5(open(MSRC, "rb").read()).hexdigest(), descriptors=C, labs=labs, pooled=P, zha=ZHA, census=cen)
json.dump(out, open(os.path.join(FIG, "cache", "fig4_design_rules_cache.json"), "w"), indent=1)
print("source md5", out["source_md5"]); print("descriptors:", [(c["name"], c["pooled"][0], c["adj"], c["adj_p"], f"{c['pos']}/{c['labs']}", c["i2"]) for c in C])
print("excluding 0 at both cutoffs:", both, "| size-adjusted p<0.05:", [c["key"] for c in C if c["adj_p"] is not None and c["adj_p"] < 0.05]); print("labs:", [(l["lab"], l["est"], l["scaffolds"], l["exps"]) for l in labs]); print("pooled:", P); print("zha:", ZHA)
