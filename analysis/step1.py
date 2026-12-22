import sys; sys.path.insert(0,'.')
from core import *
d=load(); fr=d[d['mode']=='frequency']
res=[]
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    if code=='FIRESTARTER' and gpu=='A40': pass
    k,rm=clean(s)
    if len(k)<8: print('skip',code,gpu,bench,len(k)); continue
    f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values
    p=fit_hinge(f,W); q=fit_perf(f,P)
    fe,E=energy_curve(k); fstar=fe[np.argmin(E)]
    fm=model_opt(p,q,f.min(),f.max())
    feq5=np.sqrt(p['ft']**2+p['W0']/p['a2']) if p['a2']>0 else f.max()
    res.append(dict(code=code,gpu=gpu,bench=bench,npts=len(k),nrm=len(rm),**p,**q,fstar=fstar,
      fmodel=fm,feq5=feq5,reg_model=regret(fe,E,fm),reg_eq5=regret(fe,E,feq5),reg_ft=regret(fe,E,p['ft']),
      reg_def=E[-1]/E.min()-1,fdef=f.max()))
r=pd.DataFrame(res); r.to_csv('./fits.csv',index=False)
md=r[r.code!='FIRESTARTER']
print(len(r),'sweeps;',len(md),'MD'); print(r.groupby('code').size())
print('RMSE mean all %.2f, MD median %.2f'%(r.rmse.mean(),md.rmse.median()))
print(md.groupby('gpu').ft.agg(['median','mean','std']))
for c in ['reg_def','reg_eq5','reg_ft','reg_model']:
    print(c,'mean %.2f med %.2f max %.1f'%(100*r[c].mean(),100*r[c].median(),100*r[c].max()))
print('clock err model mean',(r.fmodel-r.fstar).abs().mean())
