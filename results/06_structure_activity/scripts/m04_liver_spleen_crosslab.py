"""M04: cross-lab liver<->spleen concordance (shared potency) and spleen-minus-liver selectivity ~ 60 features, IV experiments with both organs.
Per block: organ percentile = within-block midrank pct (never z arithmetic across organs; ZH_2023 is experiment_x_model_target).
AH_2026 organ = mean percentile over the organ's cell subsets (liver: 4, spleen: 5), per strain.
Lab = unit of replication (blocks within lab n-weighted Fisher z)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m_common import *
d=vivo()
iv=d[d.Route_of_administration=='intravenous']
def organ_of(t):
    for o in ('liver','spleen','lung','blood','heart','kidney','brain'):
        if t==o or t.startswith(o+'_'): return o
    return None
iv=iv.assign(organ=iv.Model_target.map(organ_of))
iv=iv[iv.organ.isin(['liver','spleen','lung'])]
def pct_by_target(g): return g.groupby('IL_SMILES').Experiment_value.mean().pipe(lambda s:(s.rank()-0.5)/len(s))

STORED=['Heavy.Atoms','Molecular.Weight','Topological.Polar.Surface.Area','Hydrogen.Bond.Acceptors','Hydrogen.Bond.Donors','LogP','Nitrogen.Count','Rotatable.Bonds','num_protonatable_nitrogens','Num_carbon_in_tail','Molar.Refractivity']
ft=feats().set_index('IL_SMILES')
st=d.drop_duplicates('IL_SMILES').set_index('IL_SMILES')[STORED].astype(float)
ft=ft.join(st,how='left'); ALLF=FEATS+STORED
def build(iv):
    blocks=[]
    for (e,stn),g in iv.groupby(['Experiment_ID','Model_type']):
        if not {'liver','spleen'}<=set(g.organ): continue
        per={}
        for o in ('liver','spleen','lung'):
            go=g[g.organ==o]
            if go.empty: continue
            per[o]=pd.concat([pct_by_target(gt) for _,gt in go.groupby('Model_target')],axis=1).mean(1)
        T=pd.DataFrame(per).dropna(subset=['liver','spleen'])
        for o in T.columns: T[o]=(T[o].rank()-0.5)/T[o].notna().sum()
        blocks.append(dict(exp=e,strain=stn,lab=g.lab.iloc[0],n=len(T),T=T,clean=e in CLEAN,caveat_frac=g.caveat.mean(),unit=g.value_normalization_unit.iloc[0]))
    return pd.DataFrame(blocks)
def lab_agg(df,col='rho',wcol='n'):
    df=df.dropna(subset=[col]).copy(); df['z']=np.arctanh(df[col].clip(-.999,.999)); df['w']=(df[wcol]-3).clip(lower=1)
    return df.groupby('lab').apply(lambda g:pd.Series(dict(z=np.average(g.z,weights=g.w),w=g.w.sum(),nb=len(g))),include_groups=False)
def summarize(L):
    k=len(L)
    if k==0: return {}
    mu,se,tau2,I2=p3meta.re_meta(L.z.values,1/L.w.values) if k>1 else (L.z.iloc[0],np.nan,0,0)
    out=dict(n_labs=k,rho_RE=float(np.tanh(mu)),rho_labmean=float(np.tanh(L.z.mean())),pos=int((L.z>0).sum()),neg=int((L.z<0).sum()),I2=I2,
             p_t=float(stats.ttest_1samp(L.z,0).pvalue) if k>=3 else np.nan)
    if k>=3:
        lo=[float(np.tanh(L.z.drop(i).mean())) for i in L.index]; out.update(loo_min=min(lo),loo_max=max(lo))
    return out
def block_rhos(B,variant,min_n=10):
    rows=[]
    for _,b in B.iterrows():
        if b.n<min_n: continue
        T=b['T']; F=ft.reindex(T.index)
        y=(T.spleen-T.liver).values; pot=((T.spleen+T.liver)/2).values; hv=F['heavy'].values.astype(float)
        for f in ALLF:
            x=F[f].values.astype(float)
            if variant=='raw': r=p3meta.rho_block(x,y,min_n,3)
            elif variant=='potency': r=p3meta.partial_rank(x,y,pot) if np.isfinite(x).sum()>=min_n else None
            elif variant=='size': r=p3meta.partial_rank(x,y,hv)
            if r: rows.append(dict(feature=f,exp=b.exp,strain=b.strain,lab=b.lab,rho=r[0],n=r[1]))
    return pd.DataFrame(rows)
def screen(B,variant,min_labs):
    br=block_rhos(B,variant); res=[]
    if br.empty: return pd.DataFrame(),br
    for f,g in br.groupby('feature'):
        s=summarize(lab_agg(g)); s.update(feature=f,variant=variant,n_blocks=len(g),n_lipids=int(g.n.sum())); res.append(s)
    R=pd.DataFrame(res)
    if R.empty: return R,br
    R=R[R.n_labs>=min_labs].copy(); R['q_t']=p3meta.bh(R.p_t.fillna(1).values); return R,br
if __name__=='__main__':
    cohorts={'all':iv,'nocaveat':iv[~iv.caveat],'chemistry_only':iv[iv.design_axis=='chemistry'],'clean':iv[iv.clean],
             'drop_Mitchell':iv[iv.lab!='Mitchell MJ'],'drop_LiuS':iv[iv.lab!='Liu S'],'B6_only':iv[iv.Model_type=='Mouse_B6']}
    allR=[]
    for cn,sub in cohorts.items():
        B=build(sub)
        if B.empty: print(cn,'no blocks'); continue
        print('==',cn,[(r.exp,r.strain,r.n) for r in B.itertuples()])
        conc=[dict(exp=b.exp,strain=b.strain,lab=b.lab,n=b.n,rho=stats.spearmanr(b['T'].liver,b['T'].spleen)[0]) for _,b in B.iterrows()]
        conc=pd.DataFrame(conc)
        if cn=='all': conc.to_csv(RES+'/m04_liver_spleen_concordance.csv',index=False); print(conc.round(3).to_string())
        c10=conc[conc.n>=10]
        print('liver~spleen',cn,{k:(round(v,3) if isinstance(v,float) else v) for k,v in summarize(lab_agg(c10)).items()})
        for v in ('raw','potency','size'):
            R,br=screen(B,v,3 if cn=='all' else 2)
            if R.empty: continue
            R['cohort']=cn; allR.append(R)
            if cn=='all': br.to_csv(f'{RES}/m04_block_rhos_{v}.csv',index=False)
    A=pd.concat(allR); A.to_csv(RES+'/m04_spleen_liver_feature_screen.csv',index=False)
    pd.set_option('display.width',220,'display.max_rows',300)
    cols=['feature','n_labs','rho_labmean','rho_RE','pos','neg','p_t','q_t','I2','loo_min','loo_max']
    for v in ('raw','potency','size'):
        x=A[(A.cohort=='all')&(A.variant==v)]; print('---',v,'family size',len(x)); print(x.sort_values('p_t').head(10)[cols].round(3).to_string())
    key=['head_heavy','heavy','Heavy.Atoms','Topological.Polar.Surface.Area','Nitrogen.Count','tail_total_C','spacer_total_C','n_basic_N','tail_C_frac','LogP','n_tails','n_ester','n_hydroxyl','n_tertiary_amine','Num_carbon_in_tail']
    for f in key:
        x=A[(A.feature==f)]
        print(f); print(x[['cohort','variant','n_labs','rho_labmean','pos','neg','p_t','loo_min','loo_max']].round(3).to_string(index=False))
