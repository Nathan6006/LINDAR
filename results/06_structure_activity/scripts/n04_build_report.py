"""Stream N: assemble the folk-rule scorecard (outputs/cache/n04_scorecard.csv, n04_scorecard_table.md,
n04_parts.md) from the n01/n02/n03 outputs. Every number printed comes from those files."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3lib
RES = p3lib.OUT; ROOT = p3lib.ROOT
S = pd.read_csv(os.path.join(RES, "n01_summary.csv"))
LS = pd.read_csv(os.path.join(RES, "n02_labsplit_summary.csv"))
LR = pd.read_csv(os.path.join(RES, "n02_labsplit_rule.csv"))
PC = pd.read_csv(os.path.join(RES, "n02_placebo_calibration.csv"))
WS = pd.read_csv(os.path.join(RES, "n03_withinseries.csv"))
doc = open(os.path.join(p3lib.INPUTS, "n_rules.md")).read()

# ---- rule metadata parsed from the rule table (inputs/n_rules.md)
META = {}
for ln in doc.splitlines():
    m = re.match(r"^\| (N\d\d|C1|P1-P3) \|(.*)\|$", ln)
    if m:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        META[cells[0]] = dict(statement=cells[1], source=cells[2], feature=cells[3], contrast=cells[4], s=cells[5], unit=cells[6])
META["N39a"] = dict(META["N39"]); META["N39b"] = dict(META["N39"])
META["N39a"]["statement"] = META["N39"]["statement"] + " [(a) hepatic-line pairs vs liver]"
META["N39b"]["statement"] = META["N39"]["statement"] + " [(b) hepatic minus non-hepatic]"
for k in ("P1", "P2", "P3"): META[k] = META["P1-P3"]
NOTES = {
 "N02": "same feature as N01 (rank-identical); counted twice in the BH family as declared",
 "N23": "rank-equivalent to N24 (r=t/h vs f=r/(1+r)); counted twice in BH family as declared",
 "N24": "rank-equivalent to N23",
 "N25": "ratio of two stored Crippen/TPSA descriptors; size-reducible",
 "N26": "reproduces stream B atlas exactly (instrument check)",
 "N27": "size rule: adjustment undefined (NA)",
 "N28": "uses computed free-lipid basicity, not measured particle pKa: tests the rule's window only through a proxy",
 "N29": "same proxy limitation; window shifted +2.5 per Carrasco 2021",
 "N22": "class-partition artefact (amine count), seen in an earlier analysis",
 "N31": "cationic-helper identity varies within lipid in <3 labs",
 "N38": "shared-publication pair table (A66 primary: 39 pairs); 69% of pairs from one publication; fragile",
 "N39a": "reused stream-E pair table", "N39b": "reused stream-E pair table",
 "N40": "d is a z difference of block means; per-lab values only; labs with both clinical lipids in one block are few",
 "N41": "cargo moderation needs >=3 labs per cargo",
}
ARMS = {"cross": ["cross"], "vitro/vivo": ["vitro", "vivo"]}
def arms_of(rid): return ["cross"] if rid in ("N38", "N39a", "N39b") else ["vitro", "vivo"]
ALLR = ["N%02d" % i for i in range(1, 38)] + ["N38", "N39a", "N39b", "N40", "N41", "C1", "P1", "P2", "P3"]
P = S[S.primary]

def get(rid, arm, cohort="all", adj="raw"):
    x = P[(P.rule == rid) & (P.arm == arm) & (P.cohort == cohort) & (P.adj == adj)]
    return x.iloc[0] if len(x) else None

def est(r):
    if r is None or r.K < 3 or pd.isna(r.get("mu", np.nan)): return "NA"
    if r.scale == "rho":
        return f"{r.mu_rho:+.3f} [{r.lo_rho:+.3f},{r.hi_rho:+.3f}]"
    return f"{r.mu:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]"

def sgn_ok(r, s):
    if r is None or r.K < 3 or pd.isna(r.get("mu", np.nan)): return "n/a"
    return "+" if np.sign(r.mu) == s else "-"

PREC = ["SUPPORTED", "SUPPORTED_NONINF", "OPPOSITE", "WEAK", "WEAK_OPPOSITE", "UNSUPPORTED", "UNTESTABLE"]
GRADE_ORDER = ["CONFIRMED", "SUPPORTED_NOADJ", "RAW_ONLY", "OPPOSITE", "WEAK", "WEAK_OPPOSITE", "UNSUPPORTED", "UNTESTABLE"]
rows = []
for rid in ALLR:
    s = int(P[P.rule == rid].s.iloc[0]) if (P.rule == rid).any() else 1
    rec = dict(rule=rid, statement=META[rid]["statement"], source=META[rid]["source"], s=s, unit=META[rid]["unit"], note=NOTES.get(rid, ""))
    best = None
    for arm in arms_of(rid):
        r0 = get(rid, arm); r1 = get(rid, arm, "all", "A1"); r2 = get(rid, arm, "all", "A2")
        rc, rn, rm = get(rid, arm, "clean"), get(rid, arm, "nocav"), get(rid, arm, "chem")
        a = arm
        rec[f"{a}_verdict"] = r0.verdict if r0 is not None else "UNTESTABLE"
        rec[f"{a}_K"] = int(r0.K) if r0 is not None else 0
        rec[f"{a}_nblocks"] = int(r0.n_blocks) if r0 is not None and pd.notna(r0.get("n_blocks", np.nan)) else 0
        rec[f"{a}_nlip"] = (int(r0.n_lipids_distinct) if r0 is not None and pd.notna(r0.get("n_lipids_distinct", np.nan)) else
                            (int(r0.n_lipids_cells) if r0 is not None and pd.notna(r0.get("n_lipids_cells", np.nan)) else 0))
        rec[f"{a}_est"] = est(r0)
        rec[f"{a}_q"] = float(r0.q) if r0 is not None and pd.notna(r0.get("q", np.nan)) else np.nan
        rec[f"{a}_lab_pm"] = f"{int(r0.labs_pos)}+/{int(r0.labs_neg)}-" if r0 is not None and r0.K >= 1 and pd.notna(r0.get("labs_pos", np.nan)) else ""
        rec[f"{a}_I2"] = float(r0.I2) if r0 is not None and pd.notna(r0.get("I2", np.nan)) else np.nan
        rec[f"{a}_A1_verdict"] = r1.verdict if r1 is not None else "NA"
        rec[f"{a}_A1_est"] = est(r1) if r1 is not None else "NA"
        rec[f"{a}_A2_verdict"] = r2.verdict if r2 is not None else "NA"
        rec[f"{a}_clean"] = sgn_ok(rc, s) + (f"(K{int(rc.K)})" if rc is not None else "")
        rec[f"{a}_nocav"] = sgn_ok(rn, s) + (f"(K{int(rn.K)})" if rn is not None else "")
        rec[f"{a}_chem"] = sgn_ok(rm, s) + (f"(K{int(rm.K)})" if rm is not None else "")
        # natural-unit estimate
        nb = S[(S.rule == rid) & (S.arm == arm) & (S.cohort == "all") & (S.adj == "raw") & (S.scale == "beta")]
        rec[f"{a}_natural"] = (f"{nb.iloc[0].mu:+.3f} [{nb.iloc[0].lo:+.3f},{nb.iloc[0].hi:+.3f}]" if len(nb) and nb.iloc[0].K >= 3 and pd.notna(nb.iloc[0].get("mu", np.nan)) else "NA")
        lr = LR[(LR.rule == rid) & (LR.arm == arm) & (LR.adj == "raw")]
        rec[f"{a}_split_hit"] = float(lr.hit_rate.iloc[0]) if len(lr) else np.nan
        rec[f"{a}_split_rep"] = float(lr.replicated_frac.iloc[0]) if len(lr) else np.nan
        w = WS[(WS.rule == rid) & (WS.arm == arm) & (WS.scheme == "cl60")]
        rec[f"{a}_cl60"] = (f"{w.iloc[0].verdict} {w.iloc[0].mu_rho:+.3f} K{int(w.iloc[0].K)}" if len(w) and w.iloc[0].K >= 3 else "NA")
        # grade candidate
        v = rec[f"{a}_verdict"]; av = rec[f"{a}_A1_verdict"]; cl = rec[f"{a}_clean"]
        cl_ok = cl.startswith("+") or cl.startswith("n/a")
        if v in ("SUPPORTED", "SUPPORTED_NONINF"):
            if av == "NA": g = "SUPPORTED_NOADJ" if cl_ok else "RAW_ONLY"
            elif av in ("SUPPORTED", "WEAK", "SUPPORTED_NONINF") and cl_ok: g = "CONFIRMED"
            else: g = "RAW_ONLY"
        else:
            g = v
        if best is None or GRADE_ORDER.index(g) < GRADE_ORDER.index(best): best = g
    rec["grade"] = best
    rows.append(rec)
D = pd.DataFrame(rows)
D["tier"] = D.grade.map({g: i for i, g in enumerate(GRADE_ORDER)})
def minq(r):
    qs = [r.get(f"{a}_q", np.nan) for a in ("vitro", "vivo", "cross")]
    qs = [q for q in qs if pd.notna(q)]
    return min(qs) if qs else 9
D["minq"] = D.apply(minq, axis=1)
D = D.sort_values(["tier", "minq"]).reset_index(drop=True)
D.to_csv(os.path.join(RES, "n04_scorecard.csv"), index=False)

# ---------------------------------------------------------------- markdown
def fq(q): return "" if pd.isna(q) else f"{q:.3f}"
def fi(x): return "NA" if pd.isna(x) else str(int(x))
def arm_cell(r, a):
    if a == "cross" or f"{a}_verdict" in r:
        v = r[f"{a}_verdict"]
        return f"{v} (K={fi(r[f'{a}_K'])}, {r[f'{a}_est']}, q={fq(r[f'{a}_q'])})" if r[f"{a}_K"] >= 3 else f"{v} (K={fi(r[f'{a}_K'])})"
main = ["| rank | id | rule | source | testable vitro (labs/lipid-cells or distinct lipids) | testable vivo | vitro verdict (raw) | vivo verdict (raw) | adjusted verdict (vitro / vivo) | overall grade | note |", "|" + "---|" * 11]
ctrl = []
rank = 0
for _, r in D.iterrows():
    if r.rule in ("C1", "P1", "P2", "P3"): continue
    rank += 1
    if "cross_verdict" in r and pd.notna(r.get("cross_verdict", np.nan)):
        tv = f"cross: {fi(r.cross_K)} labs, {fi(r.cross_nlip)} pairs"; tvv = ""
        vit = arm_cell(r, "cross"); viv = ""
        adj = "NA (no adjustment defined)"
    else:
        tv = f"{fi(r.vitro_K)} labs / {fi(r.vitro_nlip)}"; tvv = f"{fi(r.vivo_K)} labs / {fi(r.vivo_nlip)}"
        vit = arm_cell(r, "vitro"); viv = arm_cell(r, "vivo")
        adj = f"{r.vitro_A1_verdict} ({r.vitro_A1_est}) / {r.vivo_A1_verdict} ({r.vivo_A1_est})"
    main.append(f"| {rank} | {r.rule} | {r.statement} | {r.source} | {tv} | {tvv} | {vit} | {viv} | {adj} | **{r.grade}** | {r.note} |")
open(os.path.join(RES, "n04_scorecard_table.md"), "w").write("\n".join(main))

# controls table
cl = ["| id | arm | verdict | K | estimate | q |", "|---|---|---|---|---|---|"]
for rid in ("C1", "P1", "P2", "P3"):
    for arm in ("vitro", "vivo"):
        r = get(rid, arm)
        cl.append(f"| {rid} | {arm} | {r.verdict} | {int(r.K)} | {est(r)} | {fq(r.q) if pd.notna(r.get('q',np.nan)) else 'NA'} |")

# counts
cnt = D[~D.rule.isin(["C1", "P1", "P2", "P3"])].grade.value_counts().reindex(GRADE_ORDER).fillna(0).astype(int)
nrules = int(cnt.sum())

def tbl(df, cols, fmt=None):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        INTC = {"pred_hits", "opp_hits", "n", "K", "n_labs", "n_rules"}
        out.append("| " + " | ".join(("" if pd.isna(r[c]) else (str(int(r[c])) if c in INTC else (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])))) for c in cols) + " |")
    return "\n".join(out)

detail_cols = ["rule", "vitro_K", "vitro_est", "vitro_lab_pm", "vitro_I2", "vitro_A1_est", "vitro_A2_verdict", "vitro_clean", "vitro_nocav", "vitro_chem", "vitro_natural", "vitro_split_rep", "vitro_cl60"]
det_vitro = tbl(D[~D.rule.isin(["N38", "N39a", "N39b", "C1", "P1", "P2", "P3"])], detail_cols)
detail_cols_v = [c.replace("vitro", "vivo") for c in detail_cols]
det_vivo = tbl(D[~D.rule.isin(["N38", "N39a", "N39b", "C1", "P1", "P2", "P3"])], detail_cols_v)

def row_of(rid): return D[D.rule == rid].iloc[0]
NC = ~D.rule.isin(["C1", "P1", "P2", "P3"])
confirmed = ", ".join(D[(D.grade == "CONFIRMED") & NC].rule)
rawonly = ", ".join(D[(D.grade == "RAW_ONLY") & NC].rule)
noadj = ", ".join(D[(D.grade == "SUPPORTED_NOADJ") & NC].rule)
opp = ", ".join(D[D.grade.isin(["OPPOSITE", "WEAK_OPPOSITE"]) & NC].rule)
weak = ", ".join(D[(D.grade == "WEAK") & NC].rule)
unsup = ", ".join(D[(D.grade == "UNSUPPORTED") & NC].rule)
untest = ", ".join(D[(D.grade == "UNTESTABLE") & ~D.rule.isin(["C1", "P1", "P2", "P3"])].rule)

# untestable detail
ut = ["| id | rule | vitro labs | vivo labs | why |", "|---|---|---|---|---|"]
for _, r in D[(D.grade == "UNTESTABLE") & ~D.rule.isin(["C1", "P1", "P2", "P3"])].iterrows():
    if "cross_K" in r and pd.notna(r.get("cross_K", np.nan)):
        ut.append(f"| {r.rule} | {r.statement} | cross K={fi(r.cross_K)} | | fewer than 3 labs with the contrast |")
    else:
        ut.append(f"| {r.rule} | {r.statement} | {fi(r.vitro_K)} | {fi(r.vivo_K)} | fewer than 3 labs with an eligible within-block contrast |")

ls_tbl = tbl(LS, ["arm", "adj", "n_labs", "n_rules", "mean_hits_per_split", "frac_hits_sign_kept", "frac_hits_replicated_p05", "pred_hits", "pred_sign_kept", "pred_replicated", "opp_hits", "opp_sign_kept", "opp_replicated"])
pc_tbl = tbl(PC, ["arm", "type", "n", "frac_p_lt_05", "frac_SUPPORTED_noq", "frac_OPPOSITE_noq", "frac_WEAK", "frac_WEAK_OPP", "sd_mu"])
lr_top = LR[(LR.adj == "raw") & (LR.hit_rate >= 0.10)].sort_values(["arm", "hit_rate"], ascending=[True, False])
lr_tbl = tbl(lr_top, ["arm", "rule", "hit_rate", "sign_kept_frac", "replicated_frac"])
ws_p = WS[(WS.arm == "vitro") & (WS.rule.isin(["N06", "N08", "N17", "N18", "N20", "N23", "N26", "N27", "N01", "N13"]))]
ws_tbl = tbl(ws_p.sort_values(["rule", "scheme"]), ["rule", "scheme", "K", "mu_rho", "p", "q", "verdict"])
ws_vivo = WS[(WS.arm == "vivo") & (WS.K >= 3)]
ws_vivo_tbl = tbl(ws_vivo.sort_values(["scheme", "rule"]), ["rule", "scheme", "K", "mu_rho", "p", "q", "verdict"])

c1v = get("C1", "vitro"); c1vv = get("C1", "vivo")
phr = lambda a: PC[(PC.arm == a)]
open(os.path.join(RES, "n04_parts.md"), "w").write("\n\n".join([
    "## PART_COUNTS\n" + cnt.to_string(), "## CONFIRMED " + confirmed, "## RAW_ONLY " + rawonly, "## NOADJ " + noadj, "## OPP " + opp, "## WEAK " + weak, "## UNSUP " + unsup, "## UNTEST " + untest]))
import pickle
pickle.dump(dict(main="\n".join(main), ctrl="\n".join(cl), cnt=cnt, nrules=nrules, confirmed=confirmed, rawonly=rawonly, noadj=noadj, opp=opp, weak=weak,
                 unsup=unsup, untest=untest, ut="\n".join(ut), ls=ls_tbl, pc=pc_tbl, lr=lr_tbl, ws=ws_tbl, wsv=ws_vivo_tbl, det_vitro=det_vitro, det_vivo=det_vivo),
            open(os.path.join(RES, "n04_parts.pkl"), "wb"))
print(cnt); print(D[["rule", "grade", "vitro_verdict", "vivo_verdict", "vitro_A1_verdict", "vivo_A1_verdict"]].to_string())
