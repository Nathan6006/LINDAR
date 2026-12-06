import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as c, pandas as pd, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
P=pd.read_csv(c.RES+'/v4_h3_pairs.csv.gz')
S=pd.read_csv(c.RES+'/v4_h3_classes.csv')
# direct morpholine <-> piperidine / thiomorpholine / N-Me-piperazine analog pairs
rxn={'piperidine':AllChem.ReactionFromSmarts('[C:1]1[C:2][O:3][C:4][C:5][N:6]1>>[C:1]1[C:2][C:3][C:4][C:5][N:6]1'),
     'thiomorpholine':AllChem.ReactionFromSmarts('[C:1]1[C:2][O:3][C:4][C:5][N:6]1>>[C:1]1[C:2][S:3][C:4][C:5][N:6]1'),
     'N-Me-piperazine':AllChem.ReactionFromSmarts('[C:1]1[C:2][O:3][C:4][C:5][N:6]1>>[C:1]1[C:2][N:3](C)[C:4][C:5][N:6]1')}
def canon(s):
    m=Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m else s
allheads=pd.unique(pd.concat([P.hA,P.hB]))
hc={h:canon(h) for h in allheads}
rev={}
for h,cn in hc.items(): rev.setdefault(cn,[]).append(h)
out=[]
for h in allheads:
    m=Chem.MolFromSmiles(h)
    if m is None or not m.HasSubstructMatch(Chem.MolFromSmarts('C1COCCN1')): continue
    for name,r in rxn.items():
        for ps in r.RunReactants((m,)):
            try:
                p=ps[0]; Chem.SanitizeMol(p); cn=Chem.MolToSmiles(p)
            except Exception: continue
            for h2 in rev.get(cn,[]): out.append((h,h2,name))
print('morpholine heads with a ring-O analog present:',len(set(out)))
M=pd.DataFrame(sorted(set(out)),columns=['morph','analog','analog_type'])
rows=[]
for _,r in M.iterrows():
    sub=P[((P.hA==r.morph)&(P.hB==r.analog))|((P.hA==r.analog)&(P.hB==r.morph))].copy()
    # orient: morph - analog
    sgn=np.where(sub.hA==r.morph,-1,1)  # dz = B - A; if A is morph then morph-analog = -dz
    sub['dz_m']=sub.dz*sgn*-1*-1 if False else -sub.dz*np.where(sub.hA==r.morph,-1,1)*-1
    # explicit: if hA==morph: dz=z(analog)-z(morph) -> morph-analog = -dz ; else dz=z(morph)-z(analog) -> +dz
    sub['dz_m']=np.where(sub.hA==r.morph,-sub.dz,sub.dz); sub['dpk_m']=np.where(sub.hA==r.morph,-sub.dpk,sub.dpk)
    for lab,g in sub.groupby('lab'):
        rows.append(dict(morph=r.morph,analog=r.analog,type=r.analog_type,lab=lab,n=len(g),dz=g.dz_m.mean(),dpk=g.dpk_m.mean()))
R=pd.DataFrame(rows); R.to_csv(c.RES+'/v4_h4_morph_analog.csv',index=False)
pd.set_option('display.width',200); pd.set_option('display.max_colwidth',60)
print(R.round(2).to_string())
if len(R):
    for t,g in R.groupby('type'):
        lab=g.groupby('lab').agg(dz=('dz','mean'),dpk=('dpk','mean'),n=('n','sum'))
        print(t,'labs',len(lab),'mean dz(morph-analog)',lab.dz.mean().round(3),'mean dpk',lab.dpk.mean().round(2),' pos/neg',(lab.dz>0).sum(),(lab.dz<0).sum())
