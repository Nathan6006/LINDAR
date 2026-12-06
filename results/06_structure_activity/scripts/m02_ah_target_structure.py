"""M02: AH_2026 (Mitchell; pooled barcoded screen, 109 lipids x 16 targets x 2 strains, one value scale per experiment).
Target x target rank correlation, clustering, PCA (shared potency PC1), bootstrap CIs, permutation null, cross-strain reliability."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m_common import *
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
rng=np.random.default_rng(20261124)
d=vivo(); a=d[d.Experiment_ID=='AH_2026']
M={}
for s,g in a.groupby('Model_type'):
    M[s]=g.pivot_table(index='IL_SMILES',columns='Model_target',values='Experiment_value',aggfunc='mean')
tg=list(M['Mouse_B6'].columns)
assert all(M[s].shape==(109,16) for s in M) and (M['Mouse_B6'].index==M['Mouse_APOEko'].index).all()
def spear(X): return pd.DataFrame(stats.spearmanr(X.values)[0],index=X.columns,columns=X.columns)
def pc(X,mode):
    A=X.values.copy()
    if mode=='rank': A=np.apply_along_axis(stats.rankdata,0,A)
    A=A-A.mean(0)
    if mode in('rank','zscore_target'): A=A/A.std(0)
    ev=np.linalg.svd(A,compute_uv=False)**2; ev=ev/ev.sum()
    return ev
out=[]
for s in M:
    R=spear(M[s]); R.to_csv(f'{RES}/m02_rho_matrix_{s}.csv')
    off=R.values[np.triu_indices(16,1)]
    # clustering
    D=1-R.values; np.fill_diagonal(D,0); Z=hierarchy.linkage(squareform(D,checks=False),'average')
    cl={k:hierarchy.fcluster(Z,k,'maxclust') for k in (3,4,5)}
    pd.DataFrame({'target':tg,**{f'k{k}':v for k,v in cl.items()}}).to_csv(f'{RES}/m02_clusters_{s}.csv',index=False)
    for mode in ('raw_z','zscore_target','rank'):
        ev=pc(M[s],mode)
        # bootstrap lipids
        b=[pc(M[s].iloc[rng.integers(0,109,109)],mode)[0] for _ in range(500)]
        # permutation null: shuffle each target column independently
        nulls=[]
        for _ in range(500):
            P=M[s].copy()
            for c in P.columns: P[c]=rng.permutation(P[c].values)
            nulls.append(pc(P,mode)[0])
        out.append(dict(strain=s,mode=mode,pc1=ev[0],pc1_lo=np.percentile(b,2.5),pc1_hi=np.percentile(b,97.5),pc2=ev[1],pc3=ev[2],null_pc1_95=np.percentile(nulls,95),
                        mean_offdiag_rho=off.mean(),min_rho=off.min(),max_rho=off.max()))
    # PC1 loadings (rank-mode, target-standardized)
    A=np.apply_along_axis(stats.rankdata,0,M[s].values); A=(A-A.mean(0))/A.std(0)
    U,S,Vt=np.linalg.svd(A,full_matrices=False)
    sgn=np.sign(Vt[0].sum()); load=pd.DataFrame({'target':tg,'pc1':Vt[0]*sgn,'pc2':Vt[1]*sgn}); load.to_csv(f'{RES}/m02_loadings_{s}.csv',index=False)
    sc=pd.DataFrame({'IL_SMILES':M[s].index,'pc1_score':U[:,0]*S[0]*sgn,'pc2_score':U[:,1]*S[1]}); sc.to_csv(f'{RES}/m02_pcscores_{s}.csv',index=False)
res=pd.DataFrame(out); res.to_csv(f'{RES}/m02_pca_summary.csv',index=False)
pd.set_option('display.width',250,'display.max_columns',30)
print(res.round(3).to_string())
for s in M:
    print(s); print(pd.read_csv(f'{RES}/m02_clusters_{s}.csv').sort_values('k4').to_string()); print(pd.read_csv(f'{RES}/m02_loadings_{s}.csv').round(3).to_string())
# group-level mean rho between target classes (organ and cell-class)
def grp(t):
    return t.split('_')[0]
for s in M:
    R=spear(M[s]); G=pd.Series({t:grp(t) for t in tg})
    W=R.copy(); W.values[np.diag_indices(16)]=np.nan
    print(s,'organ-level mean rho (within/between):')
    tab=pd.DataFrame({o1:{o2:np.nanmean(W.loc[G[G==o1].index,G[G==o2].index].values) for o2 in G.unique()} for o1 in G.unique()}).round(2); print(tab)
    tab.to_csv(f'{RES}/m02_organ_rho_{s}.csv')
# cross-strain reliability per target (lipid-level Spearman between strains), and of PC1 score
rel=[]
for t in tg: rel.append(dict(target=t,rho_B6_vs_KO=stats.spearmanr(M['Mouse_B6'][t],M['Mouse_APOEko'][t])[0]))
rel=pd.DataFrame(rel)
s1=pd.read_csv(f'{RES}/m02_pcscores_Mouse_B6.csv'); s2=pd.read_csv(f'{RES}/m02_pcscores_Mouse_APOEko.csv')
print('PC1 score rho B6 vs KO',stats.spearmanr(s1.pc1_score,s2.pc1_score)[0],'PC2',stats.spearmanr(s1.pc2_score,s2.pc2_score)[0])
rel.to_csv(f'{RES}/m02_strain_reliability.csv',index=False); print(rel.round(3).to_string())
# is the strain-pair correlation of off-diagonal target correlations preserved
print('corr of rho matrices B6 vs KO',stats.pearsonr(spear(M['Mouse_B6']).values[np.triu_indices(16,1)],spear(M['Mouse_APOEko']).values[np.triu_indices(16,1)])[0])
