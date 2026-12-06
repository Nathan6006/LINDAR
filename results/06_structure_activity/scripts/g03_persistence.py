"""G03: hit persistence by relation type.
Per (block, molecule) mean value (molecule = stereo-free canonical SMILES; blocks >= MIN lipids).  Tie-aware fractional
top25 / top10 / dead25 membership w (expected membership under random tie-breaking, quota-exact).
Ordered pairs (i in block A, j in block B), relation class by (lab, experiment, arm) of A,B and a pair key:
  mol     : j is the SAME molecule as i (A != B)
  cl06 / cl07 : j a DIFFERENT molecule in the same Butina cluster (count-ECFP4 Tanimoto >= 0.6 / 0.7; f01_clusters.csv.gz); A may equal B
  size    : j a different-cl06-cluster molecule in the same global Heavy.Atoms decile (size-matched non-neighbour baseline)
Statistic per unit (lab for same-lab relations; lab-pair for cross-lab): p_tt = P(j in outcome | i in outcome) = sum w_i w_j / sum w_i,
p_nt = P(j in outcome | i not in outcome) = sum (1-w_i) w_j / sum (1-w_i). Persistence = p_tt - p_nt (ΔP) and RR = p_tt/p_nt.
STRATIFIED (primary): p_tt, p_nt are Cochran-Mantel-Haenszel standardised over strata = BLOCK PAIR (A,B) (NOT cluster: within a cluster every i is paired with the same j set, so stratifying by cluster would erase the association being measured; first attempt did that and gave exactly 0 - discarded),
omega_s = S_t S_n/(S_t+S_n); this removes the composition confound (pooled pair sums mix block pairs / clusters with different top rates; the pooled version is
kept in columns pooled_* to show the artefact: pooled cross-lab neighbour dP is negative purely through composition).
Macro-average over units (each lab / lab pair once); bootstrap over units (units sharing a lab are NOT independent: also jackknife over labs).
All sums are computed with sparse matrix products over cluster/molecule indicator matrices (exact, no pair enumeration).
usage: python3 -I g03_persistence.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import *
import scipy.sparse as sp
from g02_benchmarks import flat, block_tables, bench_keys, CLIN

OUTC = {"top25": (0.25, "top"), "top10": (0.10, "top"), "dead25": (0.25, "bottom")}


def build(mode, min_block, drop=frozenset()):
    ts = []
    for arm in ("vitro", "vivo"):
        t = block_tables(arm, mode, min_block); t["arm"] = arm; ts.append(t)
    t = pd.concat(ts, ignore_index=True)
    t = t[~t.flat.isin(drop)]
    sz = t.groupby("block").value.transform("size"); t = t[sz >= min_block].reset_index(drop=True)
    cl = pd.read_csv(os.path.join(RES, "f01_clusters.csv.gz"))
    cl["flat"] = cl.IL_SMILES.map(flat); cl = cl.groupby("flat").agg(cl06=("cl06", "first"), cl07=("cl07", "first")).reset_index()
    ft = pd.read_csv(os.path.join(RES, "mol_features.csv.gz"), usecols=["IL_SMILES", "heavy"]); ft["flat"] = ft.IL_SMILES.map(flat)
    ft = ft.groupby("flat").heavy.first().reset_index()
    t = t.merge(cl, on="flat", how="left").merge(ft, on="flat", how="left")
    t["size_bin"] = pd.qcut(t.drop_duplicates("flat").set_index("flat").heavy, 10, labels=False, duplicates="drop").reindex(t.flat).values
    return t


def key_matrix(t, mols, col):
    """molecules x keys one-hot"""
    k = t.drop_duplicates("flat").set_index("flat")[col].reindex(mols)
    codes, uni = pd.factorize(k)
    return sp.csr_matrix((np.ones(len(mols)), (np.arange(len(mols)), codes)), shape=(len(mols), len(uni)))


def pair_sums(t, w, mols, blocks, Mk):
    """returns dict of dense [A,B] matrices: tt, t_, nt, n_ for key matrix Mk (molecules x keys)."""
    midx = {m: i for i, m in enumerate(mols)}; bidx = {b: i for i, b in enumerate(blocks)}
    r = t.block.map(bidx).values; c = t.flat.map(midx).values
    W = sp.csr_matrix((w, (r, c)), shape=(len(blocks), len(mols)))
    P = sp.csr_matrix((np.ones(len(t)), (r, c)), shape=(len(blocks), len(mols)))
    Nn = P - W
    if Mk is None:
        Kw, Kp, Kn = W, P, Nn
    else:
        Kw, Kp, Kn = W @ Mk, P @ Mk, Nn @ Mk
    f = lambda X, Y: (X @ Y.T).toarray()
    return dict(tt=f(Kw, Kw), t_=f(Kw, Kp), nt=f(Kn, Kw), n_=f(Kn, Kp))


def cmh(Stt, St, Snt, Sn):
    """stratum arrays -> (omega, omega*p_tt, omega*p_nt); strata with St<=0 or Sn<=0 are dropped"""
    ok = (St > 1e-9) & (Sn > 1e-9)
    with np.errstate(all="ignore"):
        om = np.where(ok, St * Sn / (St + Sn), 0.0)
        a = np.where(ok, Stt / np.where(ok, St, 1), 0.0); b = np.where(ok, Snt / np.where(ok, Sn, 1), 0.0)
    return om, om * a, om * b


def persistence(mode, min_block, drop=frozenset(), tag=""):
    t = build(mode, min_block, drop)
    mols = sorted(t.flat.unique()); blocks = sorted(t.block.unique())
    meta = t.groupby("block").agg(lab=("lab", "first"), exp=("exp", "first"), arm=("arm", "first"), n=("value", "size")).loc[blocks]
    midx = {m: i for i, m in enumerate(mols)}; bidx = {b: i for i, b in enumerate(blocks)}
    r = t.block.map(bidx).values; c = t.flat.map(midx).values
    t["sz_cl"] = t.size_bin.astype(str) + "_" + t.cl06.astype(str)
    M = {"cl06": key_matrix(t, mols, "cl06"), "cl07": key_matrix(t, mols, "cl07"), "sizecl": key_matrix(t, mols, "sz_cl")}
    # bin of each sizecl key
    kb = t.drop_duplicates("flat").set_index("flat")
    sc_codes, sc_uni = pd.factorize(kb["sz_cl"].reindex(mols)); bin_of_key = pd.Series(kb["size_bin"].reindex(mols).values).groupby(sc_codes).first().values
    bcodes, buni = pd.factorize(bin_of_key); G = sp.csr_matrix((np.ones(len(bcodes)), (np.arange(len(bcodes)), bcodes)), shape=(len(bcodes), len(buni)))
    Msize = key_matrix(t, mols, "size_bin")
    A_lab = meta.lab.values; A_exp = meta.exp.values; A_arm = meta.arm.values; nb = len(blocks)
    same_lab = A_lab[:, None] == A_lab[None, :]; same_exp = A_exp[:, None] == A_exp[None, :]; eye = np.eye(nb, dtype=bool)
    rel = np.full((nb, nb), "", dtype=object)
    rel[same_lab & same_exp & ~eye] = "same_exp_other_block"; rel[same_lab & ~same_exp] = "same_lab_other_exp"; rel[~same_lab] = "other_lab"; rel[eye] = "same_block"
    armpair = np.char.add(np.char.add(A_arm[:, None].astype(str), ">"), A_arm[None, :].astype(str))
    out = []
    for oc, (q, side) in OUTC.items():
        w = np.zeros(len(t))
        for bk, ix in t.groupby("block").indices.items():
            w[ix] = quota_weights(t.value.values[ix], q, side)[0]
        W = sp.csr_matrix((w, (r, c)), shape=(nb, len(mols))); P = sp.csr_matrix((np.ones(len(t)), (r, c)), shape=(nb, len(mols))); Nn = P - W
        # per type: dict of [nb,nb] arrays: pooled sums (tt,t_,nt,n_) and CMH (om, om_ptt, om_pnt)
        T = {}
        # same molecule: strata = block pair
        Smol = {"tt": (W @ W.T).toarray(), "t_": (W @ P.T).toarray(), "nt": (Nn @ W.T).toarray(), "n_": (Nn @ P.T).toarray()}
        om, a_, b_ = cmh(Smol["tt"], Smol["t_"], Smol["nt"], Smol["n_"])
        T["mol"] = dict(**Smol, om=om, oa=a_, ob=b_)
        def sums(Mk):
            Kw, Kp, Kn = (W, P, Nn) if Mk is None else (W @ Mk, P @ Mk, Nn @ Mk)
            f = lambda X, Y: (X @ Y.T).toarray()
            return dict(tt=f(Kw, Kw), t_=f(Kw, Kp), nt=f(Kn, Kw), n_=f(Kn, Kp))
        Sc = {k: sums(M[k]) for k in ("cl06", "cl07", "sizecl")}; Ssz = sums(Msize)
        for ty in ("cl06", "cl07", "size_only"):
            if ty != "size_only": S_ = {k: Sc[ty][k] - Smol[k] for k in Smol}
            else: S_ = {k: Ssz[k] - Sc["sizecl"][k] for k in Smol}   # same size bin, different (size,cl06) key = same size bin & different cl06 cluster
            om, a_, b_ = cmh(S_["tt"], S_["t_"], S_["nt"], S_["n_"])
            T[ty] = dict(**S_, om=om, oa=a_, ob=b_)
        for ty, S in T.items():
            for relname in ("same_block", "same_exp_other_block", "same_lab_other_exp", "other_lab"):
                if ty == "mol" and relname == "same_block": continue
                m_rel = rel == relname
                df = pd.DataFrame({"A": np.where(m_rel)[0], "B": np.where(m_rel)[1]})
                for k in S: df[k] = S[k][df.A, df.B]
                df["armpair"] = armpair[df.A, df.B]; df["labA"] = A_lab[df.A]; df["labB"] = A_lab[df.B]
                df["unit"] = np.where(df.labA <= df.labB, df.labA + "|" + df.labB, df.labB + "|" + df.labA) if relname == "other_lab" else df.labA
                for ap, g in list(df.groupby("armpair")) + [("any", df)]:
                    u = g.groupby("unit")[["tt", "t_", "nt", "n_", "om", "oa", "ob"]].sum()
                    u = u[(u.t_ >= 2) & (u.n_ >= 2) & (u.om >= 0.5)]
                    if len(u) == 0: continue
                    ptt = u.oa / u.om; pnt = u.ob / u.om
                    out.append(dict(mode=mode, min_block=min_block, tag=tag, outcome=oc, pairtype=ty, relation=relname, armpair=ap, n_units=len(u),
                                    n_labs=len(set(sum([x.split("|") for x in u.index], []))), pair_weight_t=u.t_.sum(),
                                    p_tt=ptt.mean(), p_nt=pnt.mean(), dP=(ptt - pnt).mean(), RR=ptt.mean() / pnt.mean() if pnt.mean() > 0 else np.nan,
                                    pooled_ptt=(u.tt / u.t_).mean(), pooled_pnt=(u.nt / u.n_).mean(), pooled_dP=((u.tt / u.t_) - (u.nt / u.n_)).mean(), base=q,
                                    units_pos=int(((ptt - pnt) > 0).sum()), units_neg=int(((ptt - pnt) < 0).sum()), n_units_om_ge5=int((u.om >= 5).sum()),
                                    dP_units_om_ge5=float((ptt - pnt)[u.om >= 5].mean()) if (u.om >= 5).any() else np.nan, _u=u.assign(ptt=ptt, pnt=pnt)))
    return out


def finish(rows, rng, nboot=1000):
    res = []
    for r in rows:
        u = r.pop("_u"); dP = (u.ptt - u.pnt).values; n = len(u)
        bs = [np.mean(dP[rng.integers(0, n, n)]) for _ in range(nboot)] if n >= 3 else [np.nan]
        labs = sorted(set(sum([x.split("|") for x in u.index], [])))
        jk = []
        for L in labs:
            keep = [i for i in u.index if L not in i.split("|")]
            if keep: jk.append((u.loc[keep, "ptt"] - u.loc[keep, "pnt"]).mean())
        r["dP_boot_lo"] = np.nanpercentile(bs, 2.5); r["dP_boot_hi"] = np.nanpercentile(bs, 97.5)
        r["dP_jack_min"] = min(jk) if jk else np.nan; r["dP_jack_max"] = max(jk) if jk else np.nan
        res.append(r)
    return pd.DataFrame(res)


def main():
    rng = np.random.default_rng(11)
    keys = bench_keys(); clin = set(k for b in CLIN for k in keys[b]); allb = set(k for v in keys.values() for k in v)
    cfgs = [("all", 10, frozenset(), "primary"), ("all", 30, frozenset(), "min30"), ("clean", 10, frozenset(), "clean"),
            ("nocav", 10, frozenset(), "nocav"), ("chem", 10, frozenset(), "chem"), ("all", 10, frozenset(allb), "no_benchmarks")]
    allr = []
    for mode, mb, drop, tag in cfgs:
        rows = persistence(mode, mb, drop, tag); allr.append(finish(rows, rng)); print(tag, len(rows), flush=True)
    pd.concat(allr).to_csv(os.path.join(RES, "g03_persistence.csv"), index=False)

if __name__ == "__main__":
    main()
