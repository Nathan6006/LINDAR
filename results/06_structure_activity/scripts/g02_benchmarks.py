"""G02: benchmark lipids as yardsticks and screen yield.
Benchmarks are matched by IL_name -> stereo-free canonical SMILES (all spellings/stereo variants of the same flat structure pool).
Per block (>=10 lipids after collapsing stereo variants; sensitivity >=20; only 8-16 blocks per benchmark have even 10 lipids) that contains benchmark b:
  pct_b   = (#lipids below b + 0.5 #ties(other)) / (n-1)   within-block percentile of b
  f_beat  = #lipids with value > b / (n-1)                  fraction of the block's OTHER lipids that beat b (strict)
  M,K     = n-1, #beating b; first-hit position under random permutation = (M+1)/(K+1) (exact); P(>=1 hit in N draws) = 1-(1-f)^N (independent draws from the block's pool; N can exceed the block size)
Lab-level = mean over the lab's blocks; across labs: median / IQR / bootstrap-over-labs CI of the median; LOLO range.
Raw values are never compared across experiments; only within-block ranks.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import *
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from scipy.stats import hypergeom

BENCH = {"MC3": ["DLin-MC3-DMA", "Dlin-MC3-DMA"], "SM-102": ["SM-102"], "ALC-0315": ["ALC-0315"], "C12-200": ["C12-200"],
         "cKK-E12": ["cKK-E12", "CKK-E12"], "KC2": ["KC2"], "L319": ["L319"], "5A2-SC8": ["5A2-SC8"], "306O10": ["306O10", "A306_O10"],
         "306Oi10": ["306Oi10"], "OF-02": ["OF-02"], "Lipid5(Moderna)": ["Moderna_lipid5"]}
ABSENT = ["DODAP", "98N12-5", "C14-494 (C12-494 exists, different lipid)", "LP01", "A6", "DLin-DMA", "DODMA", "DLin-KC3-DMA"]
CLIN = ("MC3", "SM-102", "ALC-0315")
NS = [10, 20, 50, 100, 200, 500, 1000]


def flat(s, cache={}):
    if s not in cache:
        m = Chem.MolFromSmiles(s); cache[s] = Chem.MolToSmiles(m, isomericSmiles=False) if m else s
    return cache[s]


def bench_keys():
    d = pd.concat([p3lib.load("vitro"), p3lib.load("vivo")])
    out = {}
    for b, names in BENCH.items():
        sm = d[d.IL_name.isin(names)].IL_SMILES.unique()
        out[b] = sorted(set(flat(s) for s in sm if s))
    return out


def block_tables(arm, mode, min_block):
    d = arm_rows(arm, mode)
    d = d[d.IL_SMILES != ""].copy()
    d["flat"] = d.IL_SMILES.map(flat)
    t = d.groupby(["block", "flat"]).agg(value=("Experiment_value", "mean"), lab=("lab", "first"), exp=("Experiment_ID", "first")).reset_index()
    sz = t.groupby("block").value.transform("size")
    return t[sz >= min_block]


def standing(arm, mode, min_block, keys, size_adj=False):
    t = block_tables(arm, mode, min_block)
    hv = pd.read_csv(os.path.join(RES, "mol_features.csv.gz"), usecols=["IL_SMILES", "heavy"])
    hv["flat"] = hv.IL_SMILES.map(flat); hv = hv.groupby("flat").heavy.first()
    t["heavy"] = t.flat.map(hv)
    rows = []
    for bk, g in t.groupby("block"):
        v = g.value.values; n = len(v)
        present = {}
        for b, ks in keys.items():
            for k in ks:
                if k in set(g.flat): present.setdefault(b, []).append(k)
        ents = []
        for b, ks in present.items():
            x = float(np.mean([g.loc[g.flat == k, "value"].iloc[0] for k in ks])); ents.append((b, x, set(ks)))
        cl = [e for e in ents if e[0] in CLIN]
        if len(cl) >= 2:
            allk = set().union(*[e[2] for e in cl])
            ents.append(("CLIN_MAX(best of MC3/SM-102/ALC-0315 present)", max(e[1] for e in cl), allk))
            ents.append(("CLIN_MIN(worst of MC3/SM-102/ALC-0315 present)", min(e[1] for e in cl), allk))
        for b, x, ks in ents:
            oth = g[~g.flat.isin(ks)]; vo = oth.value.values; M = len(vo)
            if M < 5: continue
            K = int((vo > x).sum()); ties = int((vo == x).sum())
            pct = ((vo < x).sum() + 0.5 * ties) / M
            hb = float(np.nanmean(g.loc[g.flat.isin(ks), "heavy"]))
            sm = oth[(oth.heavy >= 0.75 * hb) & (oth.heavy <= 1.25 * hb)] if np.isfinite(hb) else oth.iloc[:0]
            Ks = int((sm.value.values > x).sum()); Ms = len(sm)
            r = dict(arm=arm, bench=b, block=bk, lab=g.lab.iloc[0], exp=g.exp.iloc[0], n=n, M=M, K=K, ties=ties, pct=pct, f_beat=K / M,
                     first_hit=(M + 1) / (K + 1), M_size=Ms, K_size=Ks, f_beat_size=Ks / Ms if Ms >= 20 else np.nan, value_z=x, max_z=v.max())
            for N in NS:
                r[f"p1_N{N}"] = 1 - (1 - K / M) ** N     # P(>=1 beats the benchmark in a screen of N lipids drawn independently from the block's lipid pool)
                r[f"exph_N{N}"] = N * K / M
            r["N90"] = int(next((N for N in range(1, M + 1) if (1 - hypergeom.cdf(0, M, K, N)) >= 0.9), np.nan)) if K > 0 else np.nan
            r["N90_binom"] = float(np.log(0.1) / np.log(1 - K / M)) if 0 < K < M else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def lab_table(b):
    if len(b) == 0: return pd.DataFrame()
    num = [c for c in b.columns if c in ("pct", "f_beat", "first_hit", "f_beat_size", "N90_binom") or c.startswith("p1_N") or c.startswith("exph_N")]
    g = b.groupby(["arm", "bench", "lab"]).agg(n_blocks=("block", "size"), n_lipids=("n", "sum"), K=("K", "sum"), M=("M", "sum"), **{c: (c, "mean") for c in num}).reset_index()
    g["f_beat_pooled"] = g.K / g.M
    return g


def across_labs(lt, rng, col="f_beat", nboot=2000):
    rows = []
    for (arm, bench), g in lt.groupby(["arm", "bench"]):
        x = g[col].dropna().values
        if len(x) < 1: continue
        med = np.median(x)
        bs = [np.median(rng.choice(x, len(x))) for _ in range(nboot)] if len(x) >= 3 else [np.nan, np.nan]
        lo = [np.median(np.delete(x, i)) for i in range(len(x))] if len(x) >= 3 else [np.nan]
        rows.append(dict(arm=arm, bench=bench, col=col, n_labs=len(x), n_blocks=int(g.n_blocks.sum()), median=med, q25=np.quantile(x, .25), q75=np.quantile(x, .75),
                         min=x.min(), max=x.max(), boot_lo=np.nanpercentile(bs, 2.5), boot_hi=np.nanpercentile(bs, 97.5), lolo_min=np.min(lo), lolo_max=np.max(lo)))
    return pd.DataFrame(rows)


def variance_components(b):
    """between-lab vs within-lab (between blocks) variance of benchmark percentile (one-way random effects, ANOVA moment)."""
    rows = []
    for (arm, bench), g in b.groupby(["arm", "bench"]):
        labs = g.groupby("lab").pct.agg(["mean", "size", "var"])
        k = len(labs); N = len(g)
        if k < 2 or N < 4: continue
        grand = g.pct.mean()
        ssb = (labs["size"] * (labs["mean"] - grand) ** 2).sum(); ssw = ((g.pct - g.lab.map(labs["mean"])) ** 2).sum()
        msb = ssb / (k - 1); dfw = N - k; msw = ssw / dfw if dfw > 0 else np.nan
        n0 = (N - (labs["size"] ** 2).sum() / N) / (k - 1)
        s2b = max(0.0, (msb - msw) / n0) if np.isfinite(msw) else np.nan
        rows.append(dict(arm=arm, bench=bench, n_labs=k, n_blocks=N, sd_pct_blocks=g.pct.std(), var_between_lab=s2b, var_within_lab=msw,
                         icc=s2b / (s2b + msw) if np.isfinite(msw) and (s2b + msw) > 0 else np.nan))
    return pd.DataFrame(rows)


def pairwise(allb):
    """blocks containing two benchmarks: does benchmark A beat B?  per lab -> fraction of labs A>B (sign over labs)"""
    rows = []
    for arm, g in allb.groupby("arm"):
        g = g[~g.bench.str.startswith("CLIN_")]
        piv = g.pivot_table(index=["block", "lab"], columns="bench", values="value_z")
        for A in piv.columns:
            for Bn in piv.columns:
                if A >= Bn: continue
                x = piv[[A, Bn]].dropna()
                if len(x) == 0: continue
                x = x.reset_index(); x["d"] = np.sign(x[A] - x[Bn])
                lab = x.groupby("lab").d.mean()
                rows.append(dict(arm=arm, A=A, B=Bn, n_blocks=len(x), n_labs=len(lab), labs_A_wins=int((lab > 0).sum()), labs_B_wins=int((lab < 0).sum()), labs_mixed=int((lab == 0).sum()),
                                 blocks_A_wins=int((x.d > 0).sum()), blocks_B_wins=int((x.d < 0).sum())))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(7)
    keys = bench_keys()
    kinfo = {b: len(v) for b, v in keys.items()}
    print("benchmark flat structures:", kinfo)
    out = {}
    for name, mode, mb in [("primary", "all", 10), ("min20", "all", 20), ("clean", "clean", 10), ("nocav", "nocav", 10), ("chem", "chem", 10)]:
        b = pd.concat([standing(a, mode, mb, keys) for a in ("vitro", "vivo")], ignore_index=True)
        out[name] = b
        b.to_csv(os.path.join(RES, f"g02_blocks_{name}.csv"), index=False) if name in ("primary", "min20") else None
        lt = lab_table(b); lt.to_csv(os.path.join(RES, f"g02_labtable_{name}.csv"), index=False)
        parts = [across_labs(lt, rng, c) for c in ("f_beat", "pct", "first_hit", "f_beat_size", "N90_binom")]
        parts += [across_labs(lt, rng, f"p1_N{N}") for N in NS] + [across_labs(lt, rng, f"exph_N{N}") for N in NS]
        pd.concat(parts).to_csv(os.path.join(RES, f"g02_summary_{name}.csv"), index=False)
        print(name, "bench-block rows", len(b), flush=True)
    b = out["primary"]
    variance_components(b).to_csv(os.path.join(RES, "g02_variance_components.csv"), index=False)
    # pairwise on min15 (more blocks)
    pairwise(out["primary"]).to_csv(os.path.join(RES, "g02_pairwise.csv"), index=False)
    json.dump(dict(benchmark_flat_structures=kinfo, absent=ABSENT), open(os.path.join(RES, "g02_meta.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
