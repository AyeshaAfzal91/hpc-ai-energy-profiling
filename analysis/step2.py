import sys, json; sys.path.insert(0,'.')
from core import *
d=load(); fr=d[d['mode']=='frequency']; cp=d[d['mode']=='powercap']
r=pd.read_csv('./fits.csv')
out={}
sw={}
for (code,gpu,bench),s in fr.groupby(['code','gpu','bench']):
    k,rm=clean(s); sw[(code,gpu,bench)]=(k,rm)
# ---------- prior rule (segment fit) ----------
pr=[]
for i,row in r.iterrows():
    k,_=sw[(row.code,row.gpu,row.bench)]
    f=k.setting.values.astype(float); W=k.power.values
    fe,E=energy_curve(k)
    for ms,lab in [(6,'ms6'),(3,'ms3')]:
        if len(f)<2*ms: continue
        sg=fit_segments(f,W,ms)
        ok=sg['a2']>0
        if ok:
            for wlab,w0 in [('W0lo',sg['W0']),('W0hi',sg['W0h'])]:
                fp=np.sqrt(max(w0,0)/sg['a2'])
                pr.append(dict(code=row.code,gpu=row.gpu,bench=row.bench,var=lab+wlab,fp=fp,fstar=row.fstar,
                    reg=regret(fe,E,fp),err=abs(np.clip(fp,f.min(),f.max())-row.fstar),below=fp<row.fstar,inrange=fp))
        else: pr.append(dict(code=row.code,gpu=row.gpu,bench=row.bench,var=lab+'neg',fp=np.nan,fstar=row.fstar,reg=np.nan,err=np.nan,below=np.nan,inrange=np.nan))
pr=pd.DataFrame(pr)
for v,g in pr.groupby('var'):
    g2=g.dropna(subset=['reg'])
    print('prior',v,len(g),'valid',len(g2),'reg mean %.1f med %.1f max %.1f err %.0f below %d diff %.0f'%(100*g2.reg.mean(),100*g2.reg.median(),100*g2.reg.max(),g2.err.mean(),g2.below.sum(),(g2.fstar-g2.fp).mean()))
pr.to_csv('./prior.csv',index=False)
