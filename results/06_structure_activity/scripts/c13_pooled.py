"""C13 pooled (chemist-unit) classes, built from the same pair observations as c05:
  MORPH   : any G class whose one side is exactly morpholin-4-yl (*N1CCOCC1) and whose other side is a nitrogen-containing, oxygen-free
            fragment (NMe2, NEt2, pyrrolidinyl, piperidinyl, CH2NR2, azepanyl, ...). delta = value(morpholinyl) - value(other amine).
  UNSAT_pc: all UNSAT classes (C=C added, Delta=1..3, any number of sites), delta per added C=C = dz / Delta.
  AMIDE_ESTER: XCO NH>>O (amide -> ester at every site), delta = value(ester) - value(amide).
  TAIL_pc : RUN_T pairs, delta per added tail carbon (dz / (Delta*nsites))  [c10 gives the length-dependence].
Each: lab-level RE (Hartung-Knapp), equal-weight lab mean, LOLO, all variants, and 400 random lab-split validations
(discovery half p<0.05 with >=2 labs; validation = other half has >=2 labs; report same-sign and same-sign&p<0.05 fractions).
Exploratory: pooled definitions were chosen AFTER seeing c05 (post hoc), so p-values are descriptive.
Writes outputs/cache/c13_pooled.csv, c13_pooled_labs.csv, c13_pooled_split.json."""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import p3lib, c03_obs, c04_agg, c05_catalog as c5

RNG = np.random.default_rng(13)
clean = set(p3lib.audited_clean_experiments())
P = c5.load_pairs()
cat = pd.read_csv(os.path.join(p3lib.OUT, "c05_catalog.csv"))
def morph_member(k):
    if " @" not in k: return None
    L, E = k.rsplit(" @", 1)[0].split(">>")
    for a, b, sgn in ((L, E, +1), (E, L, -1)):          # a = candidate morpholinyl side
        if a == "*N1CCOCC1" and "N" in b.replace("*N1CCOCC1", "") and "O" not in b and "n" not in b.replace("N", ""):
            return sgn          # +1: delta = E - L already morph - other if morph is E
    return None
def morph_sign(k):
    L, E = k.rsplit(" @", 1)[0].split(">>")
    return +1 if E == "*N1CCOCC1" else -1 if L == "*N1CCOCC1" else None
members = {}
for k in P.key.unique():
    if " @" in k:
        L, E = k.rsplit(" @", 1)[0].split(">>")
        side = E if E == "*N1CCOCC1" else L if L == "*N1CCOCC1" else None
        if side is None: continue
        other = L if side == E else E
        if "N" in other and "O" not in other and "n" not in other and "S" not in other:
            members[k] = ("MORPH", morph_sign(k), 1.0)
    elif k.startswith("UNSAT"):
        members[k] = ("UNSAT_pc", +1, float(re.search(r"\+(\d)", k).group(1)))
    elif k.startswith("XCO NH>>O"):
        members[k] = ("AMIDE_ESTER", +1, 1.0)
    elif k.startswith("RUN_T"):
        d = int(re.search(r"\+(\d)", k).group(1)); members[k] = ("TAIL_pc", +1, float(d))   # carbons: multiplied by nsites below
P = P[P.key.isin(members)].copy()
P["cls"] = P.key.map(lambda k: members[k][0]); P["sgn"] = P.key.map(lambda k: members[k][1]); P["unit"] = P.key.map(lambda k: members[k][2])
rows = []; labrows = []; split = {}
for arm in ("vitro", "vivo"):
    o = c03_obs.build_obs(P[["pid", "molL", "molE"]], arm, clean).merge(P[["pid", "key", "cls", "sgn", "unit"]], on="pid")
    # RUN_T carbons = unit * nsites (nsites from key: "1site" / "2+sites" not exact) -> use c02 nsites
    s2 = pd.read_csv(os.path.join(p3lib.OUT, "c02_pairs_nf.csv.gz"))
    s2["pid"] = "S" + s2.index.astype(str)
    o = o.merge(s2[["pid", "nsites"]], on="pid", how="left")
    o.loc[o.cls == "TAIL_pc", "unit"] = o.unit * o.nsites
    V = c5.variants(o)
    for vn, (mask, col) in V.items():
        x = o[mask & o[col].notna()].copy()
        x["delta"] = x[col] * x.sgn / x.unit
        x["key"] = x.cls; x["arm"] = arm; x["lab"] = x.lab.astype(str)
        lt = c04_agg.lab_table(x)
        for (k, a), g in lt.groupby(["key", "arm"]):
            s = c04_agg.summarize(g, rng=RNG); s.update(cls=k, arm=a, variant=vn); rows.append(s)
            if vn == "primary":
                labrows.append(g.assign(variant=vn))
                # lab-split validation
                labs = g.lab.values
                if len(labs) >= 6:
                    acc = dict(n=0, same=0, same_p05=0, both_p05_same=0)
                    for _ in range(400):
                        perm = RNG.permutation(len(g)); A = perm[: len(g) // 2]; B = perm[len(g) // 2:]
                        ra = c04_agg.re_hk(g.est.values[A], g["var"].values[A]); rb = c04_agg.re_hk(g.est.values[B], g["var"].values[B])
                        if len(A) < 2 or len(B) < 2: continue
                        acc["n"] += 1; sm = np.sign(ra["mu"]) == np.sign(rb["mu"])
                        acc["same"] += int(sm); acc["same_p05"] += int(sm and rb["p"] < 0.05 and ra["p"] < 0.05)
                    split[f"{k}_{a}"] = dict(k_labs=len(labs), **acc, frac_halves_same_sign=acc["same"] / max(1, acc["n"]), frac_both_halves_p05_same_sign=acc["same_p05"] / max(1, acc["n"]))
R = pd.DataFrame(rows); R.to_csv(os.path.join(p3lib.OUT, "c13_pooled.csv"), index=False)
pd.concat(labrows).to_csv(os.path.join(p3lib.OUT, "c13_pooled_labs.csv"), index=False)
json.dump(split, open(os.path.join(p3lib.OUT, "c13_pooled_split.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(R[["cls", "arm", "variant", "k_labs", "n_pairs", "n_blocks", "mu", "mu_equal", "ci_lo", "ci_hi", "p_hk", "I2", "labs_pos", "labs_neg", "lolo_min", "lolo_max"]].round(3).to_string(index=False))
print(json.dumps(split, indent=1))
