"""F04: simple-rule mining with honest lab-split validation.
Rule = conjunction of <=3 literals (feature >= t or feature <= t, t from the global decile grid of that feature) on interpretable molecule
descriptors. Rule-positive lipid in a block is a HIT if it lies in that block's top quartile (pct > 0.75).
Lift (lab) = sum over the lab's evaluable blocks of observed hits / sum of expected hits (n_pos * block base rate); a block is evaluable for
a rule when it has >= 5 rule-positive lipids. Size-adjusted lift: expected computed within Heavy.Atoms terciles inside the block.
Discovery objective J = mean over discovery labs of log((O+1)/(E+1)) with coverage in [4%,60%] and >= max(3, half) discovery labs evaluable.
Search: beam (width 30) over literal pools, depth 1..3. Plus sklearn CART depth 3 (min leaf 150 lipids) best-lift leaf.
usage: python3 -I f04_rules.py ARM COHORT [NSPLIT]  -> outputs/cache/f04_{arm}_{cohort}_splits.csv.gz, _rules_all.csv (+ fixed/folk rule table)
"""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import sparse
import f_common as F

RULE_FEATS = ["tail_total_C", "tail_max_len", "tail_min_len", "n_tails", "tail_dbl_total", "tail_branched", "tail_branch_pts", "n_basic_N",
              "n_tertiary_amine", "n_secondary_amine", "n_primary_amine", "n_ester", "n_amide", "n_hydroxyl", "n_disulfide", "n_carbonate",
              "n_ether", "n_thioether", "LogP", "Heavy.Atoms", "Topological.Polar.Surface.Area", "Hydrogen.Bond.Donors", "Hydrogen.Bond.Acceptors",
              "Rings", "Rotatable.Bonds", "tail_C_per_basicN", "spacer_total_C", "n_EWG_within3_of_N", "n_aromatic_N", "is_cyclic_amine_head",
              "tail_unsat_frac", "Fraction.sp3.Carbons", "n_N_with_methyl", "n_piperazine", "head_heavy", "frac_heteroatom"]
NPOS_MIN = 5


class Geo:
    """Block / lab geometry for fast rule scoring."""
    def __init__(self, t, strat=True):
        self.t = t
        self.blocks = pd.unique(t.block); bi = {b: i for i, b in enumerate(self.blocks)}
        self.bidx = t.block.map(bi).values; self.N = len(t); nb = len(self.blocks)
        self.q = (t.pct.values > 0.75).astype(np.float32)
        self.S = sparse.csr_matrix((np.ones(self.N, np.float32), (self.bidx, np.arange(self.N))), shape=(nb, self.N))
        self.nb_n = np.asarray(self.S.sum(1)).ravel()
        self.base = (self.S @ self.q) / self.nb_n
        self.blab = t.groupby("block", sort=False).lab.first().reindex(self.blocks).values
        self.labs = np.array(sorted(set(self.blab)))
        # size-adjusted cells: (block, Heavy.Atoms tercile)
        ter = t.groupby("block")["Heavy.Atoms"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)).values
        cell = pd.Series(list(zip(self.bidx, ter))).astype("category").cat.codes.values
        nc = cell.max() + 1
        self.C = sparse.csr_matrix((np.ones(self.N, np.float32), (cell, np.arange(self.N))), shape=(nc, self.N))
        self.cell_block = np.zeros(nc, int); self.cell_block[cell] = self.bidx
        self.cell_base = (self.C @ self.q) / np.asarray(self.C.sum(1)).ravel()

    def lab_stats(self, R, use_labs=None, adj=False):
        """R: N x k float32 {0,1}. Returns dict arrays (labs x k): O, E, Eadj, npos, nblocks_eval; plus coverage."""
        NP = self.S @ R; NQ = self.S @ (R * self.q[:, None])
        ok = (NP >= NPOS_MIN).astype(np.float32)
        O = NQ * ok; E = (NP * self.base[:, None]) * ok
        out = dict(NPtot=NP * ok)
        labs = self.labs if use_labs is None else np.array(use_labs)
        Lm = (self.blab[None, :] == labs[:, None]).astype(np.float32)
        out["O"] = Lm @ O; out["E"] = Lm @ E; out["NP"] = Lm @ (NP * ok); out["N"] = Lm @ (self.nb_n[:, None] * ok)
        out["nbe"] = Lm @ ok
        if adj:
            CP = self.C @ R; CQ = self.C @ (R * self.q[:, None])
            okc = ok[self.cell_block]
            Ea = (CP * self.cell_base[:, None]) * okc
            Lc = (self.blab[self.cell_block][None, :] == labs[:, None]).astype(np.float32)
            out["Eadj"] = Lc @ Ea
        out["labs"] = labs
        return out


def make_literals(t, feats, qs=np.arange(0.05, 0.96, 0.10), ref=None):
    """Decile-grid literals. ref: table whose feature quantiles define the thresholds (so cohorts share one grid)."""
    L = []; names = []; seen = set()
    for f in feats:
        x = t[f].astype(float).values; ok = np.isfinite(x)
        if ok.sum() < 100: continue
        xr = (ref[f].astype(float).values if ref is not None else x); xr = xr[np.isfinite(xr)]
        ths = np.unique(np.quantile(xr, qs))
        for th in ths:
            for d in (">=", "<="):
                m = (x >= th) if d == ">=" else (x <= th)
                m = m & ok
                cov = m.mean()
                if cov < 0.04 or cov > 0.96: continue
                key = (f, d, m.tobytes())
                h = hash(m.tobytes()) if ref is None else (d, th)
                if (f, h) in seen: continue
                seen.add((f, h)); L.append(m.astype(np.float32)); names.append((f, d, float(th)))
    return np.stack(L, 1), names


def score_J(st, ndisc, cov_lo=0.04, cov_hi=0.60):
    """J per rule from lab_stats on discovery labs (uses the size-adjusted expectation when lab_stats was run with adj=True)."""
    ev = (st["NP"] >= 10)                          # lab evaluable: >=10 rule-positive lipids in evaluable blocks
    lr = np.log((st["O"] + 1) / ((st["Eadj"] if "Eadj" in st else st["E"]) + 1))
    nev = ev.sum(0)
    J = np.where(ev, lr, 0).sum(0) / np.maximum(nev, 1)
    cov = st["NP"].sum(0) / np.maximum(st["N"].sum(0), 1)
    bad = (nev < max(3, int(np.ceil(ndisc / 2)))) | (cov < cov_lo) | (cov > cov_hi)
    J = np.where(bad, -9, J)
    return J, nev, cov


def beam_search(G, L, names, disc_labs, keep, B=30, depth=3, min_gain=0.03, adj=False):
    # restrict geometry to discovery blocks by zeroing literal rows of other labs
    Ld = L * keep[:, None].astype(np.float32)
    st = G.lab_stats(Ld, use_labs=disc_labs, adj=adj)
    J, nev, cov = score_J(st, len(disc_labs))
    best = {}
    order = np.argsort(-J)[:B]
    beam = [((i,), J[i], Ld[:, i]) for i in order if J[i] > -9]
    if not beam: return best
    best[1] = (beam[0][0], beam[0][1])
    for d in range(2, depth + 1):
        cand = {}
        for lits, j0, R0 in beam:
            used = {(names[i][0], names[i][1]) for i in lits}
            R = R0[:, None] * Ld
            st = G.lab_stats(R, use_labs=disc_labs, adj=adj)
            J2, _, _ = score_J(st, len(disc_labs))
            for i in range(L.shape[1]):
                if (names[i][0], names[i][1]) in used or J2[i] <= -9: continue
                if J2[i] < j0 + min_gain: continue
                key = tuple(sorted(lits + (i,)))
                if key not in cand or cand[key][0] < J2[i]: cand[key] = (J2[i], R[:, i].copy())
        if not cand: break
        top = sorted(cand.items(), key=lambda kv: -kv[1][0])[:B]
        beam = [(k, v[0], v[1]) for k, v in top]
        best[d] = (beam[0][0], beam[0][1])
    return best


def rule_str(lits, names):
    return " & ".join(f"{names[i][0]} {names[i][1]} {names[i][2]:g}" for i in lits)


def val_stats(G, R, labs):
    """R: N-vector. Per-lab O,E,Eadj,NP for the given labs."""
    st = G.lab_stats(R[:, None].astype(np.float32), use_labs=labs, adj=True)
    return pd.DataFrame(dict(lab=st["labs"], O=st["O"][:, 0], E=st["E"][:, 0], Eadj=st["Eadj"][:, 0], NP=st["NP"][:, 0], N=st["N"][:, 0], nbe=st["nbe"][:, 0]))


def cart_leaf(G, t, feats, disc_labs, m):
    from sklearn.tree import DecisionTreeClassifier
    X = t.loc[m, feats].astype(float).fillna(-1).values
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=150, random_state=0).fit(X, G.q[m], sample_weight=t.w.values[m])
    tr = clf.tree_; paths = []
    def walk(node, conds):
        if tr.children_left[node] == -1:
            paths.append((node, conds)); return
        f, th = tr.feature[node], tr.threshold[node]
        walk(tr.children_left[node], conds + [(feats[f], "<=", th)]); walk(tr.children_right[node], conds + [(feats[f], ">", th)])
    walk(0, [])
    best = None
    for node, conds in paths:
        R = np.ones(len(t), np.float32)
        for f, d, th in conds:
            x = t[f].astype(float).fillna(-1).values; R *= ((x <= th) if d == "<=" else (x > th))
        Rd = R * m
        st = G.lab_stats(Rd[:, None], use_labs=disc_labs)
        J, nev, cov = score_J(st, len(disc_labs))
        if best is None or J[0] > best[0]: best = (J[0], R, conds)
    if best is None or best[0] <= -9: return None
    return best[0], best[1], " & ".join(f"{f} {d} {th:g}" for f, d, th in best[2])


def one_split(args):
    sid, mode = args
    rng = np.random.default_rng(1000 + sid)
    t = G.t
    if mode.startswith("lab"):
        labs = rng.permutation(G.labs); k = len(labs) // 2
        dmask = t.lab.isin(labs[:k]).values; vmask = ~dmask
    else:                                    # split EXPERIMENTS (same labs on both sides)
        exps = rng.permutation(pd.unique(t.exp)); k = len(exps) // 2
        dmask = t.exp.isin(exps[:k]).values; vmask = ~dmask
    if mode.endswith("_cd"):                 # validation lipids must have no Butina-0.6 neighbour cluster in discovery
        vmask = vmask & ~t.cl06.isin(set(t.cl06[dmask])).values
    dlabs = sorted(set(t.lab[dmask])); vlabs = list(G.labs)
    best = beam_search(G, LIT, NAMES, dlabs, keep=dmask, adj=mode.startswith("labadj"))
    cands = {}
    for d, (lits, J) in best.items():
        R = np.prod(LIT[:, list(lits)], axis=1)
        cands[f"beam_d{d}"] = (rule_str(lits, NAMES), R, J)
    if best:
        dsel = max(best); cands["beam_sel"] = cands[f"beam_d{dsel}"]
    cl = cart_leaf(G, G.t, CART_FEATS, dlabs, dmask) if not mode.startswith("labadj") else None
    if cl: cands["cart_d3"] = (cl[2], cl[1], cl[0])
    rows = []
    for method, (rs, R, J) in cands.items():
        vs = val_stats(G, R * vmask, vlabs); vs["split"] = sid; vs["method"] = method; vs["rule"] = rs; vs["J_disc"] = J
        ds = val_stats(G, R * dmask, vlabs)
        e = ds.NP >= 10
        vs["disc_O"] = ds.O.values; vs["disc_E"] = ds.E.values; vs["disc_NP"] = ds.NP.values
        vs["mode"] = mode; vs["n_val_lipids"] = int(vmask.sum()); vs["n_disc_lipids"] = int(dmask.sum())
        rows.append(vs)
    return pd.concat(rows) if rows else pd.DataFrame()


def fixed_rules():
    """A-priori ('folk') rules, written down BEFORE any result was seen. name -> list of (feature, op, threshold)."""
    return {
     "tails>=3": [("n_tails", ">=", 3)],
     "basicN>=2": [("n_basic_N", ">=", 2)],
     "tailC>=24": [("tail_total_C", ">=", 24)],
     "tailC>=24 & basicN>=2": [("tail_total_C", ">=", 24), ("n_basic_N", ">=", 2)],
     "unsat>=1": [("tail_dbl_total", ">=", 1)],
     "ester>=2": [("n_ester", ">=", 2)],
     "hydroxyl>=1": [("n_hydroxyl", ">=", 1)],
     "LogP>=7": [("LogP", ">=", 7)],
     "disulfide>=1": [("n_disulfide", ">=", 1)],
     "tertiary_amine>=1": [("n_tertiary_amine", ">=", 1)],
     "branched_tail": [("tail_branched", ">=", 1)],
     "cyclic_amine_head": [("is_cyclic_amine_head", ">=", 1)],
     "heavy>=60": [("Heavy.Atoms", ">=", 60)],
     "TPSA<=60": [("Topological.Polar.Surface.Area", "<=", 60)],
     "tailC>=24 & tails>=3": [("tail_total_C", ">=", 24), ("n_tails", ">=", 3)],
    }


def mask_of(t, conds):
    m = np.ones(len(t), bool)
    for f, op, th in conds:
        x = t[f].astype(float).values
        m &= np.isfinite(x) & ((x >= th) if op == ">=" else (x <= th))
    return m.astype(np.float32)


if __name__ == "__main__":
    arm, cohort = sys.argv[1:3]; nsplit = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["lab", "lab_cd", "exp", "exp_cd"]
    t = F.build(arm, cohort)
    G = Geo(t)
    feats = [f for f in RULE_FEATS if f in t.columns]
    LIT, NAMES = make_literals(t, feats)
    CART_FEATS = feats
    print(arm, cohort, "N", len(t), "labs", len(G.labs), "blocks", len(G.blocks), "literals", len(NAMES), flush=True)
    tag = f"f04_{arm}_{cohort}" + ("adj" if modes == ["labadj"] else "")
    # fixed (folk) rules on ALL labs (no fitting -> honest as a pre-registered test)
    fr = []
    for nm, conds in fixed_rules().items():
        R = mask_of(t, conds)
        vs = val_stats(G, R, G.labs); vs["rule"] = nm; fr.append(vs)
    pd.concat(fr).to_csv(os.path.join(F.RES, tag + "_fixed.csv"), index=False)
    t0 = time.time()
    from multiprocessing import get_context
    allsp = []
    for mode in modes:
        with get_context("fork").Pool(int(os.environ.get("P3_NPROC", "4"))) as p:
            out = p.map(one_split, [(s, mode) for s in range(nsplit)], chunksize=1)
        allsp += [o for o in out if len(o)]
        print(mode, "done", time.time() - t0, flush=True)
    sp = pd.concat(allsp)
    sp.to_csv(os.path.join(F.RES, tag + "_splits.csv.gz"), index=False)
    json.dump({"literals": [list(n) for n in NAMES]}, open(os.path.join(F.RES, tag + "_literals.json"), "w"))
    print("done", time.time() - t0, len(sp))
