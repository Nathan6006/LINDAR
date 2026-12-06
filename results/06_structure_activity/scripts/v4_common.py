"""Helpers for the head-swap analyses v4_h3 / v4_h4 (independent of p3lib/p3meta). python3 -I."""
import os, numpy as np, pandas as pd
from scipy import stats
_HERE = os.path.dirname(os.path.abspath(__file__))
_FOLDER = os.path.dirname(_HERE)                                # results/06_structure_activity
ROOT = os.path.dirname(os.path.dirname(_FOLDER))                # repository root
INPUTS = os.path.join(_FOLDER, "inputs")
RES = os.path.join(_FOLDER, "outputs", "cache")
os.makedirs(RES, exist_ok=True)

def load(which):
    d=pd.read_csv(f"{ROOT}/data/data_{which}.csv",low_memory=False,keep_default_na=False,na_values=[""])
    d["Experiment_value"]=pd.to_numeric(d["Experiment_value"],errors="coerce")
    d=d[d.Experiment_value.notna()&d.IL_SMILES.notna()].copy()
    mt=d.Model_type.fillna("NA")
    if which=="vitro": d["block"]=d.Experiment_ID+"|"+mt
    else: d["block"]=d.Experiment_ID+"|"+d.Model_target.fillna("NA")+"|"+d.Route_of_administration.fillna("NA")+"|"+mt
    return d

def mol_table(smiles):
    """flat canonical smiles + my own features, cached"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    path=RES+"/v4_mol.csv.gz"
    if os.path.exists(path):
        t=pd.read_csv(path,keep_default_na=False,na_values=[""])
        if set(smiles)<=set(t.IL_SMILES): return t
    rows=[]
    for s in sorted(set(smiles)):
        m=Chem.MolFromSmiles(s)
        if m is None: rows.append(dict(IL_SMILES=s,flat=s)); continue
        flat=Chem.MolToSmiles(m,isomericSmiles=False)
        hc=0
        for a in m.GetAtoms():
            if a.GetSymbol()=="C" and not a.GetIsAromatic() and all(n.GetSymbol()=="C" for n in a.GetNeighbors()): hc+=1
        rows.append(dict(IL_SMILES=s,flat=flat,hydroC=hc))
    t=pd.DataFrame(rows); t.to_csv(path,index=False); return t

def lipid_table(d,tab):
    """per block x lipid(flat) mean value; carries lab, descriptors (first)"""
    d=d.merge(tab[["IL_SMILES","flat","hydroC"]],on="IL_SMILES",how="left")
    g=d.groupby(["block","flat"],sort=False)
    lt=g.agg(value=("Experiment_value","mean"),n_rows=("Experiment_value","size"),lab=("lab","first"),
             exp=("Experiment_ID","first"),LogP=("LogP","first"),Rot=("Rotatable.Bonds","first"),
             Heavy=("Heavy.Atoms","first"),hydroC=("hydroC","first"),name=("IL_name","first")).reset_index()
    return lt

def topmass(v,q,upper=True):
    """tie-aware fractional membership in top q fraction (quota q*N exact)."""
    v=np.asarray(v,float); n=len(v); quota=q*n
    x=-v if upper else v
    out=np.zeros(n)
    order=np.argsort(x,kind="mergesort"); xs=x[order]
    i=0; rem=quota
    while i<n and rem>1e-12:
        j=i
        while j<n and xs[j]==xs[i]: j+=1
        g=j-i
        take=min(rem,g)
        out[order[i:j]]=take/g
        rem-=take; i=j
    return out

def dl(est,var):
    est=np.asarray(est,float); var=np.asarray(var,float); k=len(est)
    w=1/var; mu=(w*est).sum()/w.sum()
    Q=(w*(est-mu)**2).sum(); c=w.sum()-(w**2).sum()/w.sum()
    tau2=max(0,(Q-(k-1))/c) if k>1 else 0
    ws=1/(var+tau2); m=(ws*est).sum()/ws.sum(); se=np.sqrt(1/ws.sum())
    I2=max(0,(Q-(k-1))/Q) if Q>0 and k>1 else 0
    z=m/se; p=2*stats.norm.sf(abs(z))
    return dict(est=m,se=se,lo=m-1.96*se,hi=m+1.96*se,p=p,tau2=tau2,I2=I2,k=k)

def mh_logor(tabs):
    """Mantel-Haenszel log OR across list of 2x2 (a=cond&top,b=cond&notop,c=nocond&top,d=nocond&notop), RGB variance"""
    R=S=0; PR=PS_QR=QS=0
    for a,b,c,d in tabs:
        n=a+b+c+d
        if n<=0: continue
        r=a*d/n; s=b*c/n
        P=(a+d)/n; Q=(b+c)/n
        R+=r; S+=s; PR+=P*r; PS_QR+=P*s+Q*r; QS+=Q*s
    if R<=0 or S<=0: return np.nan,np.nan
    lor=np.log(R/S)
    var=PR/(2*R**2)+PS_QR/(2*R*S)+QS/(2*S**2)
    return lor,var
