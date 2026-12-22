import sys, json; sys.path.insert(0,'.')
from core import *
d=load(); fr=d[d['mode']=='frequency']; cp=d[d['mode']=='powercap']
R=pd.read_csv('./results.csv'); O=json.load(open('./numbers.json'))
# ---- caps
rows=[]
for (code,gpu,bench),c in cp.groupby(['code','gpu','bench']):
    c=c.sort_values('setting')
    rr=R[(R.code==code)&(R.gpu==gpu)&(R.bench==bench)]
    if rr.empty or len(c)<4: print('cap skip',code,gpu,bench,len(c)); continue
    rr=rr.iloc[0]
    s=fr[(fr.code==code)&(fr.gpu==gpu)&(fr.bench==bench)]; k,_=clean(s)
    Eclk=(k.power/k.perf).min(); Ec=(c.power/c.perf); Ecap=Ec.min()
    wcapmin=c.setting.min(); Wst=rr.Wstar
    # default equivalence: highest cap vs highest delivered clock
    Ehcap=Ec.iloc[-1]; Ehclk=(k.power/k.perf).iloc[-1]
    rows.append(dict(code=code,gpu=gpu,bench=bench,ncap=len(c),capmin=wcapmin,Wstar=Wst,reach=Wst>=wcapmin,
        ratio=Ecap/Eclk,defratio=Ehcap/Ehclk,bestcap=c.setting.values[np.argmin(Ec.values)],
        meas_min_cap_power=c.power.iloc[0]))
C=pd.DataFrame(rows); C.to_csv('./caps.csv',index=False)
O['caps_n']=len(C)
un=C[~C.reach]; re_=C[C.reach]
O['caps_unreach']=dict(n=len(un),mean=float(un.ratio.mean()-1),max=float(un.ratio.max()-1))
mdH=un[(un.code!='FIRESTARTER')&un.gpu.isin(['H100','H200'])]
O['caps_mdH']=dict(n=len(mdH),tot=int(((C.code!='FIRESTARTER')&C.gpu.isin(['H100','H200'])).sum()),mean=float(mdH.ratio.mean()-1),min=float(mdH.ratio.min()-1),max=float(mdH.ratio.max()-1))
mdA=C[(C.code!='FIRESTARTER')&C.gpu.isin(['A40','A100'])]
O['caps_mdA']=dict(n=len(mdA),unreach=int((~mdA.reach).sum()))
rmd=re_[re_.code!='FIRESTARTER']
O['caps_reach_md']=dict(n=len(rmd),mean=float(rmd.ratio.mean()-1),max=float(rmd.ratio.max()-1),med=float(rmd.ratio.median()-1))
O['caps_fs']=C[C.code=='FIRESTARTER'][['gpu','reach','ratio','capmin','Wstar','meas_min_cap_power']].to_dict('records')
O['caps_defratio']=dict(med=float(C.defratio.median()),min=float(C.defratio.min()),max=float(C.defratio.max()))
O['Wstar_mdH']=[float(R[(R.code!='FIRESTARTER')&R.gpu.isin(['H100','H200'])].Wstar.min()),float(R[(R.code!='FIRESTARTER')&R.gpu.isin(['H100','H200'])].Wstar.max())]
O['capmin_by_gpu']=C.groupby(['gpu','code']).capmin.min().to_dict()
O['capmin_by_gpu']={str(k):float(v) for k,v in O['capmin_by_gpu'].items()}
lc={}
for g,s in R[R.code!='FIRESTARTER'].groupby('gpu'):
    cs=C[(C.gpu==g)&(C.code!='FIRESTARTER')]
    lc[g]=f"{int((~cs.reach).sum())}/{len(cs)}"
O['lowest_cap_above']=lc
# CV of optimal clock vs optimal power
cv={}
for g,s in R[R.code!='FIRESTARTER'].groupby('gpu'):
    cvf=s.fstar.std()/s.fstar.mean(); cvw=s.Wstar.std()/s.Wstar.mean()
    cv[g]=dict(cvf=float(cvf),cvw=float(cvw),ratio=float(cvw/cvf),Wmin=float(s.Wstar.min()),Wmax=float(s.Wstar.max()),fmin=float(s.fstar.min()),fmax=float(s.fstar.max()))
O['cv']=cv
# dynamic share
md=R[R.code!='FIRESTARTER']; ds=1-md.W0/md.Wstar
O['dyn_share']=dict(min=float(ds.min()),max=float(ds.max()),med=float(ds.median()))
# ---- AICc model comparison
def aicc(sse,n,k): return n*np.log(sse/n)+2*k+2*k*(k+1)/(n-k-1)
best=dict(h=0,k=0,s=0); within2=0; kinks=[]
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k_,_=clean(s); f=k_.setting.values.astype(float); W=k_.power.values; n=len(f)
    h=fit_hinge(f,W); kk=fit_kink(f,W); sg=fit_segments(f,W,3)
    a=dict(h=aicc(h['sse'],n,4),k=aicc(kk['sse'],n,5),s=aicc(sg['sse'],n,6))
    b=min(a,key=a.get); best[b]+=1; within2+= a['h']-min(a.values())<=2
    if code!='FIRESTARTER': kinks.append(abs(kk['delta'])/abs(kk['b1']) if kk['b1']!=0 else np.nan)
    if code!='FIRESTARTER': pass
O['aicc_best']=best; O['aicc_within2']=int(within2); O['kink_med_frac']=float(np.nanmedian(kinks))
segr=[]
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k_,_=clean(s); f=k_.setting.values.astype(float); W=k_.power.values; sg=fit_segments(f,W,3)
    segr.append(np.sqrt(sg['sse']/len(f)))
O['seg_rmse_mean']=float(np.mean(segr))
# ---- threshold sensitivity
sens=[]
for lim,pl,uf,lab in [(0.97,0.2,True,'base'),(0.95,0.2,True,'lim95'),(0.99,0.2,True,'lim99'),(0.97,0.1,True,'pl01'),(0.97,0.3,True,'pl03'),(0.97,0.2,False,'nofrac'),(10,-1e9,True,'none')]:
    regs=[];fts={}
    for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
        k_,_=clean(s,lim=lim,plateau=pl,use_frac=uf)
        if len(k_)<8: continue
        f=k_.setting.values.astype(float); W=k_.power.values; P=k_.perf.values
        p=fit_hinge(f,W); q=fit_perf(f,P); fe,E=energy_curve(k_)
        regs.append(regret(fe,E,model_opt(p,q,f.min(),f.max())))
        if code!='FIRESTARTER': fts.setdefault(gpu,[]).append(p['ft'])
    sens.append(dict(lab=lab,reg=float(np.mean(regs)),**{g:float(np.median(v)) for g,v in fts.items()}))
O['sens']=sens
# noise: median abs second difference of normalised energy curves
sd=[]
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k_,_=clean(s); E=(k_.power/k_.perf).values; E=E/E.min(); sd+=list(np.abs(np.diff(E,2)))
O['noise_2nd']=float(np.median(sd))
# runs count
n_clock=sum(len(clean(s)[0])+len(clean(s)[1]) for _,s in fr.groupby(['code','gpu','bench']))
n_cap=int(sum(len(c) for (code,gpu,bench),c in cp.groupby(['code','gpu','bench']) if len(c)>=4 and not R[(R.code==code)&(R.gpu==gpu)&(R.bench==bench)].empty))
O['runs']=dict(clock=n_clock,cap=n_cap,total=n_clock+n_cap)
O['runs_by_gpu']={g:int(len(fr[fr.gpu==g])+sum(len(c) for (code,gg,bench),c in cp[cp.gpu==g].groupby(['code','gpu','bench']) if len(c)>=4)) for g in ['A40','A100','H100','H200','B300','MI300X']}
O['nsweeps_table']={f'{c}|{g}':[int(len(fr[(fr.code==c)&(fr.gpu==g)].bench.unique())),int(sum(1 for b,cc in cp[(cp.code==c)&(cp.gpu==g)].groupby('bench') if len(cc)>=4))] for c in ['AMBER','GROMACS','FIRESTARTER'] for g in ['A40','A100','H100','H200','B300','MI300X']}
json.dump(O,open('./numbers.json','w'),indent=1,default=float)
for k in ['caps_n','caps_unreach','caps_mdH','caps_mdA','caps_reach_md','caps_fs','caps_defratio','Wstar_mdH','capmin_by_gpu','lowest_cap_above','cv','dyn_share','aicc_best','aicc_within2','kink_med_frac','seg_rmse_mean','sens','noise_2nd','runs','runs_by_gpu','nsweeps_table']: print(k,O[k])
