import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as c, pandas as pd, numpy as np, itertools
from rdkit import Chem
d=c.load('vitro'); t=c.mol_table(list(d.IL_SMILES.unique())); t=t.set_index('IL_SMILES')
H=pd.read_csv(c.INPUTS+'/h5_basicity_columns.csv.gz').set_index('canonical')
d['flat']=d.IL_SMILES.map(t.flat)
tailcols=[f'IL_tail{i}_SMILES' for i in range(1,5)]
d=d[d.IL_head_SMILES.notna()&d.IL_tail1_SMILES.notna()].copy()
d['tailkey']=d[tailcols].fillna('').apply(lambda r:'|'.join(sorted(x for x in r if x)),axis=1)+'#'+d.IL_linker_SMILES.fillna('')
# need exact iso canonical for H5 join: IL_SMILES itself (exact match works)
d['pk']=d.IL_SMILES.map(H.basicity_molecular_consensus)
lt=d.groupby(['block','flat']).agg(value=('Experiment_value','mean'),lab=('lab','first'),head=('IL_head_SMILES','first'),tailkey=('tailkey','first'),pk=('pk','first'),Heavy=('Heavy.Atoms','first')).reset_index()
lt['z']=lt.groupby('block').value.transform(lambda s:(s-s.mean())/s.std(ddof=0) if s.std(ddof=0)>0 else np.nan)
mor=Chem.MolFromSmarts('C1COCCN1')
def hasmor(s):
    m=Chem.MolFromSmiles(s); return int(m is not None and m.HasSubstructMatch(mor))
heads=lt['head'].unique(); hm={h:hasmor(h) for h in heads}
arom=Chem.MolFromSmarts('[$(N-c),$([nX2]),$(N-N)]')
def ha(s):
    m=Chem.MolFromSmiles(s); return int(m is not None and m.HasSubstructMatch(arom))
harom={h:ha(h) for h in heads}
rows=[]
for (b,tk),g in lt.groupby(['block','tailkey']):
    if len(g)<2: continue
    g=g.dropna(subset=['z','pk'])
    for (i,a),(j,bb) in itertools.combinations(g.iterrows(),2):
        if a['head']==bb['head']: continue
        rows.append(dict(block=b,lab=a['lab'],hA=a['head'],hB=bb['head'],dz=bb['z']-a['z'],dpk=bb['pk']-a['pk'],mA=hm[a['head']],mB=hm[bb['head']],aA=harom[a['head']],aB=harom[bb['head']]))
P=pd.DataFrame(rows)
print('pairs',len(P),'labs',P.lab.nunique(),P.lab.value_counts().to_dict())
P.to_csv(c.RES+'/v4_h3_pairs.csv.gz',index=False)
# class-level: unordered head pair, orient so that dpk>=0 sign irrelevant; average dz per (lab,class)
P['cls']=[ '||'.join(sorted([a,b])) for a,b in zip(P.hA,P.hB)]
# orient: canonical order = sorted
def orient(r):
    a,b=sorted([r.hA,r.hB]);
    return 1 if (a==r.hA) else -1
P['o']=P.apply(orient,axis=1)
P['dz_o']=P.dz*P.o; P['dpk_o']=P.dpk*P.o
P['morph']=np.where((P.mA==1)&(P.mB==0),-1,np.where((P.mA==0)&(P.mB==1),1,0))*P.o  # +1 means oriented B morph? sign relative to orientation
# simpler: define in terms of (non-morph -> morph) direction
P['m_dir']=((P.mB-P.mA))  # +1: A->B adds morpholine
P['a_dir']=((P.aB-P.aA))
# lab x class means
G=P.groupby(['lab','hA','hB']).agg(dz=('dz','mean'),dpk=('dpk','mean'),m_dir=('m_dir','first'),a_dir=('a_dir','first'),n=('dz','size')).reset_index()
# symmetrize: add reversed
G2=G.copy(); G2['dz']=-G.dz; G2['dpk']=-G.dpk; G2['m_dir']=-G.m_dir; G2['a_dir']=-G.a_dir
S=pd.concat([G,G2])
print('classes (lab x head pair):',len(G),' with morpholine change:',(G.m_dir!=0).sum(),' with arom/aniline change:',(G.a_dir!=0).sum())
S['wt']=1
def slope(df): return (df.dpk*df.dz).sum()/(df.dpk**2).sum()
nm=S[(S.m_dir==0)]
print('slope dz per pKa unit, non-morpholine-change classes:',slope(nm),' n classes',len(nm)//2)
nm2=S[(S.m_dir==0)&(S.a_dir==0)]
print('slope excluding aromatic/aniline changes too:',slope(nm2),len(nm2)//2)
# class-level R2 (unordered)
from scipy import stats
Gn=G[G.m_dir==0]
print('class-level corr dz~dpk non-morph: r=',np.corrcoef(Gn.dz,Gn.dpk)[0,1], 'spearman',stats.spearmanr(Gn.dz,Gn.dpk)[0], 'R2',np.corrcoef(Gn.dz,Gn.dpk)[0,1]**2)
Ga=G.copy(); print('all classes: r2',np.corrcoef(Ga.dz,Ga.dpk)[0,1]**2,len(Ga))
# morpholine added classes: observed dz vs predicted
mm=S[S.m_dir==1]  # adding morpholine
s=slope(nm)
print('morpholine-adding classes n=',len(mm),'obs mean dz',mm.dz.mean(),' mean dpk',mm.dpk.mean(),' predicted',s*mm.dpk.mean())
# lab-level
for lab,g in mm.groupby('lab'): print('  ',lab,len(g),'obs',round(g.dz.mean(),3),'pred',round(s*g.dpk.mean(),3))
# aromatic heads (no morph): obs vs pred
aa=S[(S.a_dir==1)&(S.m_dir==0)]
print('aromatic/aniline-adding classes n=',len(aa),'obs',aa.dz.mean(),'dpk',aa.dpk.mean(),'pred',s*aa.dpk.mean())
for lab,g in aa.groupby('lab'): print('  ',lab,len(g),'obs',round(g.dz.mean(),3),'pred',round(s*g.dpk.mean(),3))
# regression with both indicators
import statsmodels.api as sm
Xr=sm.add_constant(S[['dpk','m_dir','a_dir']]); Xr=Xr.drop(columns='const')
r=sm.OLS(S.dz,Xr).fit(); print(r.summary().tables[1])
S.to_csv(c.RES+'/v4_h3_classes.csv',index=False)
