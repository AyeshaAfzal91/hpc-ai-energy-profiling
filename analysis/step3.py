import sys, json; sys.path.insert(0,'.')
from core import *
from scipy import stats
d=load(); fr=d[d['mode']=='frequency']; cp=d[d['mode']=='powercap']
O={}
def pct(x): return float(100*x)
S={}; rows=[]
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k,rm=clean(s); f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values
    p=fit_hinge(f,W); q=fit_perf(f,P); fe,E=energy_curve(k)
    S[(code,gpu,bench)]=dict(k=k,rm=rm,p=p,q=q,f=f,W=W,P=P,E=E,raw=s.sort_values('setting'))
O['n_clock_sweeps']=len(S); O['n_md_sweeps']=sum(1 for k in S if k[0]!='FIRESTARTER')
for key,v in S.items():
    code,gpu,bench=key; p,q,f,W,P,E=v['p'],v['q'],v['f'],v['W'],v['P'],v['E']
    i=np.argmin(E); fstar=f[i]; EDP=W/P**2; j=np.argmin(EDP); fedp=f[j]
    lo,hi=f.min(),f.max()
    fm=model_opt(p,q,lo,hi); fm1=model_opt(p,q,lo,hi,n=1)
    Pi=p['W0']/(p['a2']*p['ft']**2) if p['a2']>0 else np.inf
    feq5=p['ft']*np.sqrt(1+Pi) if np.isfinite(Pi) else hi
    C=p['a2']*feq5**2/W_hinge(p,feq5)
    fs_=q['c']/q['m'] if q['m']>0 else np.inf
    Lam=p['W0']*fs_/(p['b1']*p['ft']**2)
    memshare=q['m']/(q['c']/fstar+q['m'])
    # worse-side 10% cost
    c10=max(interp_E(f,E,0.9*fstar),interp_E(f,E,1.1*fstar))/E.min()-1 if (0.9*fstar>=lo and 1.1*fstar<=hi) else np.nan
    # held-out
    mask=np.abs(f-fstar)>0.2*fstar; nb=(f[mask]<fstar).sum(); na=(f[mask]>fstar).sum()
    ho=dict(reg_ho_model=np.nan,reg_ho_eq5=np.nan,err_ho=np.nan,fho=np.nan)
    if nb>=3 and na>=3 and mask.sum()>=8:
        ph=fit_hinge(f[mask],W[mask]); qh=fit_perf(f[mask],P[mask]); fh=model_opt(ph,qh,lo,hi)
        fh5=np.sqrt(ph['ft']**2+ph['W0']/ph['a2']) if ph['a2']>0 else hi
        ho=dict(reg_ho_model=regret(f,E,fh),reg_ho_eq5=regret(f,E,fh5),err_ho=abs(fh-fstar),fho=fh)
    # EDP held-out
    maskE=np.abs(f-fedp)>0.2*fedp; nbE=(f[maskE]<fedp).sum(); naE=(f[maskE]>fedp).sum()
    reg_edp_ho=np.nan
    if nbE>=3 and naE>=3 and maskE.sum()>=8:
        ph=fit_hinge(f[maskE],W[maskE]); qh=fit_perf(f[maskE],P[maskE]); fh=model_opt(ph,qh,lo,hi,n=1)
        reg_edp_ho=np.interp(fh,f,EDP)/EDP.min()-1
    rows.append(dict(code=code,gpu=gpu,bench=bench,npts=len(f),nrm=len(v['rm']),**p,c=q['c'],m=q['m'],r2=q['r2'],
        fstar=fstar,fedp=fedp,fmodel=fm,fmodel_edp=fm1,feq5=feq5,Pi=Pi,C=C,fs=fs_,Lam=Lam,memshare=memshare,c10=c10,
        reg_def=E[-1]/E.min()-1, reg_eq5=regret(f,E,feq5), reg_ft=regret(f,E,p['ft']), reg_model=regret(f,E,fm),
        err_model=abs(fm-fstar), err_eq5=abs(np.clip(feq5,lo,hi)-fstar),
        reg_edp=np.interp(fm1,f,EDP)/EDP.min()-1, err_edp=abs(fm1-fedp), reg_edp_ho=reg_edp_ho,
        edp_exist=2*p['a2']*p['ft']/p['b1'],
        save_E=1-E.min()/E[-1], loss_E=1-P[i]/P[-1], save_EDPpt=1-E[j]/E[-1], loss_EDPpt=1-P[j]/P[-1],
        Wstar=W[i], fdef=hi, elast=0.5*Pi/(1+Pi), **ho))
R=pd.DataFrame(rows)
# ---------- LOWO two-point & table (MD only)
md=R[R.code!='FIRESTARTER'].copy()
tp=[];tb=[];tperr=[];tberr=[]
for idx,row in md.iterrows():
    oth=md[(md.gpu==row.gpu)&(md.index!=idx)]
    if len(oth)<2:   # LOWO needs other workloads on the same GPU (not available for the single B300 workload)
        tp.append(np.nan); tperr.append(np.nan); tb.append(np.nan); tberr.append(np.nan); continue
    fto=oth.ft.median(); kap=(oth.a2/oth.b1).median()
    v=S[(row.code,row.gpu,row.bench)]; f,W,P,E=v['f'],v['W'],v['P'],v['E']
    i1=np.argmin(np.abs(f-0.55*fto)); i2=np.argmin(np.abs(f-0.9*fto))
    if i1==i2: i2=min(i2+1,len(f)-1)
    f1,f2=f[i1],f[i2]
    b1=(W[i2]-W[i1])/(f2-f1); W0=W[i1]-b1*f1
    t1,t2=1/P[i1],1/P[i2]; c=(t1-t2)/(1/f1-1/f2); m=t1-c/f1
    if m<0: m=0.; c=np.mean([t1*f1,t2*f2])
    p=dict(W0=W0,b1=b1,a2=kap*b1,ft=fto); q=dict(c=c,m=m)
    fh=model_opt(p,q,f.min(),f.max()); tp.append(regret(f,E,fh)); tperr.append(abs(fh-row.fstar))
    ftab=oth.fstar.median(); tb.append(regret(f,E,ftab)); tberr.append(abs(np.clip(ftab,f.min(),f.max())-row.fstar))
md['reg_2pt']=tp; md['reg_tab']=tb; md['err_2pt']=tperr; md['err_tab']=tberr
R=R.merge(md[['code','gpu','bench','reg_2pt','reg_tab','err_2pt','err_tab']],on=['code','gpu','bench'],how='left')
R.to_csv('./results.csv',index=False)
def summ(col,sub=None):
    x=(R if sub is None else sub)[col].dropna()
    return dict(n=int(len(x)),mean=float(x.mean()),med=float(x.median()),max=float(x.max()),p90=float(x.quantile(.9)))
md=R[R.code!='FIRESTARTER']
for c in ['reg_def','reg_eq5','reg_ft','reg_model','reg_edp']: O[c]=summ(c)
for c in ['reg_ho_model','reg_ho_eq5','err_ho','reg_2pt','reg_tab','err_2pt','err_tab','reg_edp_ho']: O[c+'_md']=summ(c,md)
O['reg_ho_model_all']=summ('reg_ho_model'); O['err_model']=summ('err_model'); O['err_eq5']=summ('err_eq5'); O['err_edp']=summ('err_edp')
O['rmse_mean_all']=float(R.rmse.mean()); O['rmse_med_md']=float(md.rmse.median())
O['edp_exist_range']=[float(R.edp_exist.min()),float(R.edp_exist.max())]
O['r2_min_md']=float(md.r2.min()); O['r2_med_md']=float(md.r2.median())
O['memshare']=summ('memshare',md); O['memshare_fs']=[float(R[R.code=='FIRESTARTER'].memshare.max())]
O['Lam']=dict(min=float(md.Lam.min()),max=float(md.Lam.max()),med=float(md.Lam.median()))
O['fs_md']=dict(min=float(md.fs.min()),med_by_gpu=md.groupby('gpu').fs.median().to_dict())
O['Pi_med']=float(md.Pi.median()); O['Pi_range']=[float(md.Pi.min()),float(md.Pi.max())]
O['elast']=dict(min=float(md.elast.min()),max=float(md.elast.max()),med=float(md.elast.median()))
O['C']=dict(med=float(md.C.median()),q1=float(md.C.quantile(.25)),q3=float(md.C.quantile(.75)))
O['c10']=summ('c10',md)
O['save_E']=dict(med=float(R.save_E.median()),min=float(R.save_E.min()),max=float(R.save_E.max()))
O['loss_E_med']=float(R.loss_E.median()); O['save_EDP_med']=float(R.save_EDPpt.median()); O['loss_EDP_med']=float(R.loss_EDPpt.median())
O['above_ft_frac']=float((md.fstar>=md.ft).mean()); O['below_ft']=md[md.fstar<md.ft][['gpu','bench','fstar','ft']].to_dict('records')
# within-GPU correlation measured vs predicted (model)
O['within_gpu_r']={g:float(np.corrcoef(s.fstar,s.fmodel)[0,1]) for g,s in md.groupby('gpu')}
O['within_gpu_r_eq5']={g:float(np.corrcoef(s.fstar,s.feq5)[0,1]) for g,s in md.groupby('gpu')}
O['fstar_range_gpu']={g:[float(s.fstar.min()),float(s.fstar.max()),float(s.fstar.median())] for g,s in md.groupby('gpu')}
# pooled phase law
x=np.sqrt(1+md.Pi); y=md.fstar/md.ft; O['phase_r']=float(np.corrcoef(x,y)[0,1])
gm=md.groupby('gpu').fstar.transform('median'); O['phase_r_null']=float(np.corrcoef(x,gm/md.ft)[0,1])
# curvature regression
cur={}
for g,s in md.groupby('gpu'):
    lr=stats.linregress(s.b1,s.a2); n=len(s)
    tcrit=stats.t.ppf(.975,n-2)
    cur[g]=dict(r=float(lr.rvalue),kappa=float(lr.slope),kappa_ci=float(tcrit*lr.stderr),a0=float(lr.intercept),
        t0=float(lr.intercept/lr.intercept_stderr),a0_frac=float(lr.intercept/s.a2.median()),
        a2_fold=float(s.a2.max()/s.a2.min()),ratio_med=float((s.a2/s.b1).median()),ratio_cv=float((s.a2/s.b1).std()/(s.a2/s.b1).mean()),
        ft_med=float(s.ft.median()),ft_mean=float(s.ft.mean()),ft_sd=float(s.ft.std()),W0_med=float(s.W0.median()),
        W0_cv=float(s.W0.std()/s.W0.mean()),feq5_med=float(s.feq5.median()),fstar_med=float(s.fstar.median()),
        reg_tab=float(s.reg_tab.mean()),reg_2pt=float(s.reg_2pt.mean()),save=float(s.save_E.median()),n=n)
O['gpu']=cur
O['kink_note']='see step4'
json.dump(O,open('./numbers.json','w'),indent=1,default=float)
print(json.dumps({k:O[k] for k in O if k not in ('gpu','below_ft')},indent=0,default=float)[:6000])
print(pd.DataFrame(cur).T.round(4).to_string())
