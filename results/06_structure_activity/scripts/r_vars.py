"""Stream R: the declared architecture variable list (name, description, column/xfun, binary, scope).
Family size = len(VARS). Scope = lipids kept (a mask on the block table) -- e.g. unsaturation questions only among has_tail lipids."""
import numpy as np
T = lambda g: g.has_tail.values == 1
def _and(*f):
    return lambda g: np.logical_and.reduce([h(g) for h in f])

VARS = []
def V(name, desc, col=None, binary=False, xfun=None, scope=T, group="", unit=""):
    VARS.append(dict(name=name, desc=desc, col=col, binary=binary, xfun=xfun, scope=scope, group=group, unit=unit))

# --- count / size / geometry
V("n_dom", "number of tail domains (own parse; chemist's chains)", "n_dom", group="count", unit="per extra tail", scope=lambda g: g.has_tail.values == 1)
V("n_arms", "number of hydrophobic arms (heavy paths >=6 C)", "n_arms", group="count", unit="per extra arm")
V("dom3p_vs_2", "3-4 tail domains vs 2 (N06-style; scope n_dom in 2..4)", binary=True, xfun=lambda g: (g.n_dom.values >= 3).astype(float),
  scope=lambda g: (g.n_dom.values >= 2) & (g.n_dom.values <= 4), group="count", unit="3-4 vs 2 tails")
V("arms3p_vs_2", "3+ arms vs 2 arms (scope n_arms in 2..5)", binary=True, xfun=lambda g: (g.n_arms.values >= 3).astype(float),
  scope=lambda g: (g.n_arms.values >= 2) & (g.n_arms.values <= 5), group="count", unit="3+ vs 2 arms")
V("dom1_vs_2", "1 tail domain vs 2 (scope n_dom in 1..2)", binary=True, xfun=lambda g: (g.n_dom.values == 1).astype(float),
  scope=lambda g: (g.n_dom.values >= 1) & (g.n_dom.values <= 2), group="count", unit="1 vs 2 tails")
V("n_dom6", "number of REAL tail chains (domains containing an arm >=6 C; excludes compact tert-octyl/isoprenyl-type blobs)", "n_dom6", group="count", unit="per extra real tail")
V("dom6_3p_vs_2", "3-4 real tails vs 2 (scope n_dom6 in 2..4)", binary=True, xfun=lambda g: (g.n_dom6.values >= 3).astype(float),
  scope=lambda g: (g.n_dom6.values >= 2) & (g.n_dom6.values <= 4), group="count", unit="3-4 vs 2 real tails")
V("has_compact", "has a compact leaf-bearing >=6 C blob without a >=6 C arm (tert-octyl etc.)", binary=True, xfun=lambda g: (g.n_dom_compact.values > 0).astype(float), group="count", unit="vs none")
V("tail_C_arm", "tail carbon in real-tail domains only", "tail_C_arm", group="size", unit="per tail carbon")
V("tail_C", "total tail carbon (domains incl. acyl C=O carbon)", "tail_C", group="size", unit="per tail carbon")
V("tail_C_noCO", "total tail carbon excluding acyl carbonyl carbons", "tail_C_noCO", group="size", unit="per tail carbon")
V("C_per_arm", "tail carbon per arm", "C_per_arm", group="length", unit="per carbon/arm")
V("arm_len_mean", "mean arm length (heavy path)", "arm_len_mean", group="length", unit="per carbon")
V("arm_len_max", "longest arm", "arm_len_max", group="length", unit="per carbon")
V("arm_len_min", "shortest arm", "arm_len_min", group="length", unit="per carbon")
V("main_len_mean", "mean domain main-chain length", "main_len_mean", group="length", unit="per carbon")
V("dom_len_mean", "mean domain size (C)", "dom_len_mean", group="length", unit="per carbon")
V("dom_asym", "tail asymmetry: largest minus smallest domain (C)", "dom_asym", group="asym", unit="per carbon difference", scope=lambda g: g.n_dom.values >= 2)
V("dom_asym_rel", "relative asymmetry (max-min)/(max+min)", "dom_asym_rel", group="asym", unit="0-1", scope=lambda g: g.n_dom.values >= 2)
V("arm_asym", "arm length asymmetry max-min", "arm_asym", group="asym", unit="per carbon difference", scope=lambda g: g.n_arms.values >= 2)
V("head_heavy", "heavy atoms outside tail domains", "head_heavy", group="size", unit="per head atom")
V("cone", "tail carbon per head heavy atom (cone proxy)", "tailC_per_head_atom", group="geometry", unit="per unit ratio")
V("C_per_headN", "tail carbon per head cationic/basic N", "tailC_per_headN", group="geometry", unit="per C/N")
# --- branching
V("any_branched", "any branched tail domain", "any_branched", binary=True, group="branch", unit="branched vs linear")
V("n_branched_dom", "number of branched domains", "n_branched_dom", group="branch", unit="per branched tail")
V("br_alpha", "branch adjacent to linkage (alpha/secondary-alkyl or alpha-acyl)", binary=True, xfun=lambda g: (g.n_branch_alpha.values > 0).astype(float), group="branch", unit="vs none")
V("br_beta", "branch at position 2 (Guerbet-type 2-alkyl alkoxy / 3-alkyl acyl)", binary=True, xfun=lambda g: (g.n_branch_beta.values > 0).astype(float), group="branch", unit="vs none")
V("br_remote", "branch at position >=3", binary=True, xfun=lambda g: (g.n_branch_remote.values > 0).astype(float), group="branch", unit="vs none")
V("br_longarm", "branching with a side arm >=6 C (Guerbet / sec-alkyl / 2-alkyl)", binary=True, xfun=lambda g: (g.n_long_branch.values > 0).astype(float), group="branch", unit="vs none")
V("br_methyl", "methyl side branch present (phytanyl/citronellyl/isoprenoid type)", binary=True, xfun=lambda g: (g.n_methyl_branch.values > 0).astype(float), group="branch", unit="vs none")
V("br_mid", "ethyl-pentyl side branch (2-5 C) present", binary=True, xfun=lambda g: (g.n_mid_branch.values > 0).astype(float), group="branch", unit="vs none")
# --- unsaturation
V("any_dbl", "any tail C=C", binary=True, xfun=lambda g: (g.n_dbl.values > 0).astype(float), group="unsat", unit="C=C vs none")
V("n_dbl", "number of tail C=C", "n_dbl", group="unsat", unit="per C=C")
V("dbl_per_C", "C=C per tail carbon", xfun=lambda g: g.n_dbl.values / np.maximum(g.tail_C.values, 1), group="unsat", unit="per unit fraction")
V("n_dom_unsat", "number of unsaturated tail domains", "n_dom_unsat", group="unsat", unit="per unsat tail")
V("dbl_skipped_diene", "methylene-interrupted diene/polyene present (linoleyl type)", binary=True, xfun=lambda g: (g.n_dbl_skip.values > 0).astype(float), group="unsat", unit="vs none")
V("dbl_conj", "conjugated diene present", binary=True, xfun=lambda g: (g.n_dbl_conj.values > 0).astype(float), group="unsat", unit="vs none")
V("dbl_multi_vs_mono", "polyunsat (>=2 C=C in one tail) vs monounsat, among unsaturated lipids", binary=True, xfun=lambda g: (g.dbl_max_per_dom.values >= 2).astype(float),
  scope=lambda g: (g.has_tail.values == 1) & (g.n_dbl.values >= 1), group="unsat", unit="poly vs mono")
V("dbl_omega", "omega position of first C=C (smaller = nearer chain end), unsaturated only", "dbl_omega_min", group="unsat", unit="per position", scope=lambda g: (g.has_tail.values == 1) & (g.n_dbl.values >= 1))
V("dbl_delta", "delta position of first C=C from linkage (larger = deeper), unsaturated only", "dbl_delta_min", group="unsat", unit="per position", scope=lambda g: (g.has_tail.values == 1) & (g.n_dbl.values >= 1))
# --- attachment / linker
def _is(name):
    return lambda g: (g.link_mode.values == name).astype(float)
def _frac(col):
    return lambda g: g[col].values / np.maximum(g.n_dom.values, 1)
V("fr_ester_alkoxy", "fraction of tails joined as ester on the alcohol side (R-O-C(=O)-spacer)", xfun=_frac("att_ester_alkoxy"), group="link", unit="per unit fraction")
V("fr_ester_acyl", "fraction of tails joined as ester on the acyl side (acyl chain)", xfun=_frac("att_ester_acyl"), group="link", unit="per unit fraction")
V("fr_amide_acyl", "fraction of tails as acyl amides", xfun=_frac("att_amide_acyl"), group="link", unit="per unit fraction")
V("fr_amide_N_alkyl", "fraction of tails on an amide N (N-alkyl amide, Ugi-type)", xfun=_frac("att_amide_N_alkyl"), group="link", unit="per unit fraction")
V("fr_N_alkyl", "fraction of tails directly on an amine N", xfun=_frac("att_N_alkyl_amine"), group="link", unit="per unit fraction")
V("fr_ether", "fraction of tails ether-linked", xfun=_frac("att_ether"), group="link", unit="per unit fraction")
V("fr_thio", "fraction of tails thioether/disulfide-linked", xfun=lambda g: (g.att_thioether.values + g.att_disulfide.values) / np.maximum(g.n_dom.values, 1), group="link", unit="per unit fraction")
V("fr_carbonate", "fraction of tails carbonate/carbamate-linked", xfun=lambda g: (g.att_carbonate_alkoxy.values + g.att_carbamate_alkoxy.values) / np.maximum(g.n_dom.values, 1), group="link", unit="per unit fraction")
V("any_ester_link", "any ester-linked tail (either orientation)", binary=True, xfun=lambda g: (g.n_ester_link.values > 0).astype(float), group="link", unit="vs none")
V("ester_orient", "ester via alkoxy side vs acyl side (scope: lipids whose tails are all one of the two)", binary=True,
  xfun=lambda g: (g.link_mode.values == "ester_alkoxy").astype(float), scope=lambda g: np.isin(g.link_mode.values, ["ester_alkoxy", "ester_acyl"]), group="link", unit="alkoxy vs acyl")
V("ester_vs_amide", "ester (alkoxy or acyl) vs amide_acyl tails", binary=True, xfun=lambda g: np.isin(g.link_mode.values, ["ester_alkoxy", "ester_acyl"]).astype(float),
  scope=lambda g: np.isin(g.link_mode.values, ["ester_alkoxy", "ester_acyl", "amide_acyl"]), group="link", unit="ester vs amide")
V("dN_link_min", "bonds from head N to nearest tail linkage atom", "dN_link_min", group="spacer", unit="per bond")
V("dN_link_mean", "mean bonds from head N to tail linkage atoms", "dN_link_mean", group="spacer", unit="per bond")
V("dN_ester_min", "bonds from head N to nearest ester carbonyl (tail ester links)", "dN_ester_min", group="spacer", unit="per bond", scope=lambda g: (g.has_tail.values == 1) & np.isfinite(g.dN_ester_min.values))
V("spacer_C", "carbon in leaf-less spacer segments (N-methyl, linkers)", "spacer_C", group="spacer", unit="per carbon")
# --- hetero / ring
V("ring_tail", "tail attached to a ring atom", binary=True, xfun=lambda g: (g.n_ring_tail.values > 0).astype(float), group="hetero", unit="vs none")
V("arm_OH", "hydroxyl on a tail", binary=True, xfun=lambda g: (g.n_arm_OH.values > 0).astype(float), group="hetero", unit="vs none")
V("arm_hetero", "any heteroatom substituent on a tail (OH, ketone, N, S, ring)", binary=True, xfun=lambda g: (g.n_arm_hetero.values > 0).astype(float), group="hetero", unit="vs none")
V("has_F", "fluorine in lipid", binary=True, xfun=lambda g: g.has_F.values.astype(float), group="hetero", unit="vs none")
V("has_sterol", "steroid ring system in lipid", binary=True, xfun=lambda g: g.has_sterol.values.astype(float), group="hetero", unit="vs none")

ESTIMATORS = {
    "E0_raw": dict(adj=(), strat=None),
    "E1_size": dict(adj=("HA",), strat=None),
    "E2_famFE": dict(adj=(), strat="fam"),
    "E3_famFE_size": dict(adj=("HA",), strat="fam"),
    "E4_cl60FE": dict(adj=(), strat="cl60"),
    "E5_cl60FE_size": dict(adj=("HA",), strat="cl60"),
    "E6_cl70FE_size": dict(adj=("HA",), strat="cl70"),
}
