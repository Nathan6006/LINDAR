# Literature folk rules scored by n01/n04 (rule id, statement, source, feature definition, contrast, predicted sign, unit)

Table rows parsed by `scripts/n04_build_report.py` (statement, source and unit columns are copied into the scorecard).
Feature columns are computed in `scripts/n_feat.py` and `scripts/n_core.py`.

| id | rule (statement) | literature source / family | feature x (definition) | contrast | s | unit |
|---|---|---|---|---|---|---|
| N01 | Ester (biodegradable) linkers RETAIN activity (non-inferiority) | Maier 2013 (PMID 23799535), Sabnis 2018 (29653760) | n_ester>=1; ester = `[#6][CX3](=O)[OX2][#6]` (carbonyl atoms counted) | ester vs none, rho non-inferiority margin -0.10 | + (noninf) | z, ester present |
| N02 | Ester linkers IMPROVE activity | same; Hou 2021 review | same as N01 | superiority | + | z, ester present |
| N03 | Branched tails help | Hajj 2019 (30637934) | tail_branched==1 vs 0 (has_tail) | indicator | + | z, branched |
| N04 | Unsaturated tails help | Heyes 2005 (16054724) | tail_dbl_total>=1 vs 0 (has_tail) | indicator | + | z, any C=C in tail (prior result: null) |
| N05 | Polyunsaturated (linoleyl-type, methylene-interrupted diene) tails help | Heyes 2005; Semple 2010 | n_diene>=1 vs 0; diene = `[CX3]=[CX3][CX4][CX3]=[CX3]` (has_tail) | indicator | + | z, diene present |
| N06 | 3-4 tails beat 2 | Whitehead 2014 (24969323); Miao 2019; Hou 2021 | x=1 if n_tails in {3,4}, 0 if ==2 (lipids with other tail counts excluded) | indicator | + | z, 3-4 vs 2 tails |
| N07 | Per-chain tail length optimum C12-C18 | Hou 2021; Whitehead 2014; Dong lab series | tail_mean_len in [12,18] vs outside (has_tail) | window indicator | + | z, in-window |
| N08 | Total tail carbon optimum ~30-40 | Hajj/Whitehead lipidoid SAR; Jayaraman 2012 | tail_total_C in [30,40] vs outside (has_tail) | window indicator | + | z, in-window |
| N09 | Longer tails better up to C18 | Whitehead 2014; Akinc 2008 | tail_mean_len continuous in lipids with 6<=tail_mean_len<=18 | continuous | + | z per +1 C of mean chain length |
| N10 | Amide linkers worse than ester linkers | Maier 2013; Sabnis 2018; Akinc 2008 | among lipids with (n_amide>=1 XOR n_ester>=1): x=1 if amide-only; amide = `[#6][CX3](=O)[NX3]` | indicator | - | z, amide vs ester |
| N11 | Disulfide (reducible) linker helps | Zhang/Wang bioreducible lipidoids; Akinc 2008 | n_disulfide>=1; `[SX2][SX2]` | indicator | + | z, disulfide |
| N12 | Carbonate (biodegradable) linker helps | rule list from a corpus audit | n_carbonate>=1; `[OX2][CX3](=O)[OX2]` | indicator | + | z, carbonate |
| N13 | Hydroxyl in head/tail helps (SM-102/C12-200 type) | Sabnis 2018; Love 2010 | n_hydroxyl>=1; `[OX2H][CX4]` | indicator | + | z, hydroxyl |
| N14 | N-(2-hydroxyethyl) head helps | Sabnis 2018 (SM-102); Akinc 2008 | n_N_hydroxyethyl>=1; `[NX3;!$(N-[CX3]=[O,S,N])][CX4][CX4][OX2H]` | indicator | + | z, hydroxyethylamine |
| N15 | Epoxide-derived amino-alcohol lipidoids (C12-200 class) are potent | Love 2010 (PMID 20133679) | n_aminoalcohol>=2; `[NX3;!$(N-[CX3]=O)][CH2][CH]([OX2H])[CH2][CX4]` | indicator | + | z, >=2 amino-alcohol arms |
| N16 | Tertiary amine required for activity | Semple 2010; Jayaraman 2012 | n_tert>=1 vs 0; tertiary basic N = `[NX3;H0;NOCONJ]` | indicator | + | z, tertiary amine present |
| N17 | Polyamine heads (>=2 basic N) beat mono-amine | Akinc 2008; Whitehead 2014 | among n_basic>=1: x=1 if n_basic>=2; basic N = `[NX3;NOCONJ]` | indicator | + | z, >=2 vs 1 basic N |
| N18 | Piperazine heads help | Miao 2019 (31570898); Love 2010 | n_piperazine>=1; `[NX3;!$(N-[CX3]=O)]1[CX4][CX4][NX3][CX4][CX4]1` | indicator | + | z, piperazine |
| N19 | Saturated N-heterocyclic (ring-N) heads help | Miao 2019; Whitehead 2014 | n_ring_basic>=1; `[NX3;R;NOCONJ]` | indicator | + | z, ring basic N |
| N20 | Morpholine heads are worse (low pKa) | Whitehead 2014; Hassett 2019 (prior result: negative) | n_morpholine>=1; `[NX3;!$(N-[CX3]=O)]1[CX4][CX4][OX2][CX4][CX4]1` | indicator | - | z, morpholine |
| N21 | N,N-dimethylamino head (DMA, MC3/ALC-0315 type) is optimal | Semple 2010 (20081866); Jayaraman 2012 | n_NMe2>=1; `[CH3][NX3;H0;NOCONJ][CH3]` | indicator | + | z, NMe2 present (prior result known for N-methyl) |
| N22 | Michael-addition (acrylate/acrylamide) lipidoids are potent | Akinc 2008; Whitehead 2014 | n_bAE+n_bAA>=1; `[NX3;!$(N-[CX3]=O)][CH2][CH2][CX3](=O)[OX2][#6]` or `...[CX3](=O)[NX3]` | indicator | + | z, Michael adduct (prior result: artefact) |
| N23 | Cone-shaped geometry (proxy 1): tail carbon / head size | Hou 2021; Cullis packing-parameter literature | tail_total_C / head_heavy (has_tail) | continuous | + | z per +1 ratio unit |
| N24 | Cone-shaped geometry (proxy 2): tail carbon fraction | same | tail_C_frac = tail_total_C / heavy atoms (has_tail) | continuous | + | z per +0.1 fraction |
| N25 | Cone-shaped geometry (proxy 3): hydrophobicity per polarity | same | LogP / (TPSA + 10) (stored LogP, TPSA) | continuous | + | z per +0.1 |
| N26 | More lipophilic (higher LogP) is better | Hou 2021 | stored `LogP` | continuous | + | z per +1 LogP |
| N27 | Larger lipid (more heavy atoms / MW) is better | a rule rarely stated | stored `Heavy.Atoms` | continuous | + | z per +10 heavy atoms; adjustments NA |
| N28 | Particle pKa window 6.2-6.6 (literal) maximises (hepatic) potency | Jayaraman 2012 (22782619); vivo scope = liver-target IV blocks only | pKa_h5 in [6.2,6.6] vs outside | window indicator | + | z, in-window (computed free-lipid basicity is not particle pKa: stated limitation) |
| N29 | Same window shifted to free-lipid scale (+2.5) | Carrasco 2021 (34381159) | pKa_h5 in [8.7,9.1] vs outside | window indicator | + | z, in-window |
| N30 | DOPE helper beats DSPC for transfection | Kauffman 2015; Li & Dong 2015 | rows with HL_name in {DOPE, DSPC}; x=1 DOPE; lipid FE | 2B | + | z, DOPE minus DSPC |
| N31 | Cationic helpers (DOTAP/DDAB/MDOA) beat DOPE for in vitro transfection | Cheng 2020 (SORT) / cationic-lipid literature | HL_name in {DOTAP, DDAB, MDOA} (x=1) vs DOPE | 2B | + | z, cationic minus DOPE |
| N32 | PEG-lipid at 1-2 mol% is optimal | Jayaraman 2012 (convention); Kulkarni 2018 | PEG_molratio in [1,2] vs outside | 2B window | + | z, in-window |
| N33 | Short-anchor (C14) PEG-lipid transfects better than C18 anchors | Hassett/Kulkarni PEG-shedding literature | PEG_name in C14 set {DMG-PEG2000, DMG-PEG2k, PEG2K-DMG, DMG-C-PEG2000, DMPE-PEG2000, C14-PEG2000, C14PEG2000, ALC-0159} (1) vs C18 set {DSPE-PEG2000, DSG-PEG2000} (0) | 2B | + | z, C14 minus C18 |
| N34 | Cholesterol ~38-40 mol% (35-42 window) is optimal | Jayaraman 2012; Kulkarni 2018 | CHL_molratio in [35,42] vs outside | 2B window | + | z, in-window |
| N35 | Ionizable lipid 35-50 mol% is optimal | Jayaraman 2012; Cullis lab | IL_molratio in [35,50] vs outside | 2B window | + | z, in-window |
| N36 | Higher lipid:nucleic-acid mass ratio is better (to a point) | Kauffman 2015 (DOE) | log2(IL_to_nucleicacid_massratio) | 2B continuous | + | z per doubling |
| N37 | Higher N/P (charge ratio) is better (to a point) | Kauffman 2015; Cullis lab | log2(IL_to_nucleicacid_chargeratio) | 2B continuous | + | z per doubling |
| N38 | In vitro screening predicts in vivo ranking | field assumption; A66 shared-formulation analysis | pair rho between a vitro block and a vivo block of the same publication+cargo, from `results/e01_pairs_same_pub.csv.gz` (the shared-publication pair table), lab = lab_vitro; threshold machinery re-applied (rho scale; no adjustments, arm label `cross`) | pair rho > 0 | + | Spearman rho |
| N39 | Hepatic cell lines predict liver (better than non-hepatic) | Cheng 2020; Dilliard 2021 | from `results/e03_pairs_all.csv`: (a) rho of pairs (hepatic vitro line = HepG2/Huh7/primary hepatocyte, vivo target liver*); (b) hepatic-minus-non-hepatic pair rho against liver, within lab | rho > 0; difference > 0 | + | Spearman rho |
| N40 | SM-102 outperforms DLin-MC3-DMA | Hassett 2019; Sabnis 2018; Moderna/Alnylam clinical lipids | lipids with IL_name casefold containing `sm-102`/`sm102` vs `mc3` (DLin-MC3-DMA, MC3) in the SAME block (both present); d = block mean value(SM-102) - value(MC3); lab-mean d; across labs HKSJ on d; K<3 -> UNTESTABLE | d > 0 | + | z, SM-102 minus MC3 |
| N41 | mRNA and siRNA have different optima (siRNA prefers LESS lipophilic lipids) | Kauffman 2015; Hou 2021 | cargo moderation: lab RE rho(LogP, value) in siRNA blocks minus in mRNA blocks (>=3 labs each needed, else UNTESTABLE) | difference < 0 | - | rho difference |
| C1 | CONTROL (positive): higher dose gives higher signal | trivial | log10 Dose_ug_nucleicacid; 2B continuous | within lipid | + | z per log10 dose |
| P1-P3 | CONTROL (placebo): random binary / random continuous / random library-family indicator | none | md5 hashes (section 5) | as 2A | + | none |
