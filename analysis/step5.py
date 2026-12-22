import sys, json; sys.path.insert(0,'.')
from core import *
d=load(); fr=d[d['mode']=='frequency']
R=pd.read_csv('./results.csv'); O=json.load(open('./numbers.json'))
pr=pd.read_csv('./prior.csv'); g=pr[pr['var']=='ms3W0lo']
md=g[g.code!='FIRESTARTER']
O['prior']=dict(n=int(g.reg.notna().sum()),neg=int(pr[pr['var']=='ms3neg'].shape[0]),mean=float(g.reg.mean()),med=float(g.reg.median()),max=float(g.reg.max()),
   err=float(g.err.mean()),too_low=int((g.fp<g.fstar).sum()),low_by=float((g.fstar-g.fp)[g.fp<g.fstar].mean()),
   md_n=int(len(md)),md_lt1300=int((md.fp<1300).sum()),md_fp_q=[float(md.fp.quantile(q)) for q in (0.05,0.5,0.95)],md_fp_min=float(md.fp.min()))
print(O['prior'])
# raw sweep sizes
raw=fr[fr.code!='FIRESTARTER'].groupby(['code','gpu','bench']).size(); O['sweep_size_md']=dict(med=float(raw.median()),min=int(raw.min()),max=int(raw.max()))
print('sweep size',O['sweep_size_md'])
# bootstrap CIs over workloads
rng=np.random.default_rng(7)
M=R[R.code!='FIRESTARTER']
def boot(x,B=10000):
    x=np.asarray(x); x=x[~np.isnan(x)]; idx=rng.integers(0,len(x),(B,len(x))); m=x[idx].mean(1); return [float(np.quantile(m,.025)),float(np.quantile(m,.975))]
O['ci']={c:boot(M[c]) for c in ['reg_model','reg_eq5','reg_ho_model','reg_ho_eq5','reg_2pt','reg_tab','reg_def']}
both=M.dropna(subset=['reg_ho_model','reg_ho_eq5']); O['ci_diff_ho_eq5_minus_model']=boot(both.reg_ho_eq5-both.reg_ho_model)
O['ci_diff_2pt_minus_tab']=boot(M.reg_2pt-M.reg_tab)
print(O['ci'],O['ci_diff_ho_eq5_minus_model'],O['ci_diff_2pt_minus_tab'])
# cross-code transfer (calibrate on one MD code, predict the other) on A40/A100/H100
S={}
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k,_=clean(s); S[(code,gpu,bench)]=k
xc=[]
for idx,row in M.iterrows():
    if row.gpu not in ('A40','A100','H100','H200'): continue   # both MD codes needed on the GPU
    oth=M[(M.gpu==row.gpu)&(M.code!=row.code)]
    k=S[(row.code,row.gpu,row.bench)]; f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values; E=W/P
    fto=oth.ft.median(); kap=(oth.a2/oth.b1).median()
    i1=np.argmin(np.abs(f-0.55*fto)); i2=np.argmin(np.abs(f-0.9*fto))
    b1=(W[i2]-W[i1])/(f[i2]-f[i1]); W0=W[i1]-b1*f[i1]; t1,t2=1/P[i1],1/P[i2]; c=(t1-t2)/(1/f[i1]-1/f[i2]); m=t1-c/f[i1]
    if m<0: m=0.; c=np.mean([t1*f[i1],t2*f[i2]])
    fh=model_opt(dict(W0=W0,b1=b1,a2=kap*b1,ft=fto),dict(c=c,m=m),f.min(),f.max())
    xc.append(dict(code=row.code,gpu=row.gpu,r2pt=regret(f,E,fh),rtab=regret(f,E,oth.fstar.median())))
X=pd.DataFrame(xc); O['xcode']=dict(n=len(X),r2pt=float(X.r2pt.mean()),rtab=float(X.rtab.mean()),r2pt_max=float(X.r2pt.max()),rtab_max=float(X.rtab.max()),
   by=X.groupby('code')[['r2pt','rtab']].mean().to_dict())
print('xcode',O['xcode'])
# savings with table/2pt vs default: fraction of available saving captured
cap=1-(1+M.reg_tab)/(1+M.reg_def); O['captured_tab']=dict(med=float(cap.median()),mean=float(cap.mean()))
s2=1-(1+M.reg_2pt)/(1+M.reg_def); O['save_2pt']=dict(med=float(s2.median())); O['save_opt_md_med']=float(M.save_E.median())
O['save_tab_md_med']=float(cap.median())
print('captured',O['captured_tab'],O['save_2pt'],O['save_opt_md_med'])
# printed form: count of sweeps where printed form costs more than default
O['prior_worse_than_default']=int((g.merge(R[['code','gpu','bench','reg_def']],on=['code','gpu','bench']).pipe(lambda x:(x.reg>x.reg_def).sum())))
# FIRESTARTER held-out
fsr=R[R.code=='FIRESTARTER'][['gpu','reg_model','reg_ho_model','reg_eq5','fstar','ft','memshare']]; print(fsr)
O['fs_rows']=fsr.to_dict('records')
json.dump(O,open('./numbers.json','w'),indent=1,default=float)
