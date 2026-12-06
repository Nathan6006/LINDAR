"""Stream N formulation (recipe) rules: within-lipid fixed-effect contrasts (rules N30-N37)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from n_core import rows

C14 = {"DMG-PEG2000", "DMG-PEG2k", "PEG2K-DMG", "DMG-C-PEG2000", "DMPE-PEG2000", "C14-PEG2000", "C14PEG2000", "ALC-0159"}
C18 = {"DSPE-PEG2000", "DSG-PEG2000"}
CATH = {"DOTAP", "DDAB", "MDOA"}

def _win(s, lo, hi):
    return np.where(s.notna(), ((s >= lo) & (s <= hi)).astype(float), np.nan)

def _lg(s, base):
    s = s.where(s > 0)
    return (np.log(s) / np.log(base)).round(4)

# id -> (xfun(rows)->array, is_binary, identity_rule, focal columns excluded from match key)
FORM = {
 "N30": (lambda d: np.where(d.HL_name == "DOPE", 1.0, np.where(d.HL_name == "DSPC", 0.0, np.nan)), True, True, {"HL_name"}),
 "N31": (lambda d: np.where(d.HL_name.isin(CATH), 1.0, np.where(d.HL_name == "DOPE", 0.0, np.nan)), True, True, {"HL_name"}),
 "N32": (lambda d: _win(d.PEG_molratio, 1, 2), True, False, {"PEG_molratio"}),
 "N33": (lambda d: np.where(d.PEG_name.isin(C14), 1.0, np.where(d.PEG_name.isin(C18), 0.0, np.nan)), True, True, {"PEG_name"}),
 "N34": (lambda d: _win(d.CHL_molratio, 35, 42), True, False, {"CHL_molratio"}),
 "N35": (lambda d: _win(d.IL_molratio, 35, 50), True, False, {"IL_molratio"}),
 "N36": (lambda d: _lg(d.IL_to_nucleicacid_massratio, 2).values, False, False, {"mass"}),
 "N37": (lambda d: _lg(d.IL_to_nucleicacid_chargeratio, 2).values, False, False, {"charge"}),
 "C1":  (lambda d: _lg(d.Dose_ug_nucleicacid, 10).values, False, False, {"dose"}),
}

def match_key(d, identity, focal):
    cols = []
    if "HL_name" not in focal: cols.append(d.HL_name)
    if "PEG_name" not in focal: cols.append(d.PEG_name)
    cols += [d.CHL_name, d.fifthcomponent_name]
    if "dose" not in focal: cols.append(d.Dose_ug_nucleicacid.map(lambda v: "na" if pd.isna(v) else f"{v:.3g}"))
    if "mass" not in focal: cols.append(d.IL_to_nucleicacid_massratio.round(0).fillna(-1))
    if "charge" not in focal: cols.append(d.IL_to_nucleicacid_chargeratio.round(0).fillna(-1))
    if identity:
        for c, step in (("IL_molratio", 5), ("HL_molratio", 5), ("CHL_molratio", 5), ("PEG_molratio", 0.5)):
            cols.append((d[c] / step).round(0).fillna(-1))
    k = cols[0].astype(str)
    for c in cols[1:]: k = k + "|" + c.astype(str)
    return k


def form_blocks(rid, arm, cohort, matched, min_groups=3, min_cells=10):
    xfun, binary, identity, focal = FORM[rid]
    d = rows(arm, cohort)
    d = d.copy(); d["x"] = np.asarray(xfun(d), float)
    d = d[np.isfinite(d.x)]
    if len(d) == 0: return pd.DataFrame()
    d["grp"] = d.IL_SMILES + ("||" + match_key(d, identity, focal) if matched else "")
    out = []
    for bk, g in d.groupby("eblock", sort=False):
        c = g.groupby(["grp", "x"], as_index=False).Experiment_value.mean()
        nl = c.groupby("grp").x.transform("nunique")
        c = c[nl >= 2]
        ng = c.grp.nunique(); nc = len(c)
        if ng < min_groups or nc < min_cells or nc - ng - 1 < 2: continue
        xd = c.x - c.groupby("grp").x.transform("mean"); yd = c.Experiment_value - c.groupby("grp").Experiment_value.transform("mean")
        sxx = float((xd ** 2).sum())
        if sxx < 1e-12: continue
        b = float((xd * yd).sum() / sxx); res = yd - b * xd
        s2 = float((res ** 2).sum() / (nc - ng - 1))
        out.append(dict(block=bk, lab=g.lab.iloc[0], beta=b, se=float(np.sqrt(s2 / sxx)), n=nc, rho=np.nan, ngrp=ng))
    return pd.DataFrame(out)
