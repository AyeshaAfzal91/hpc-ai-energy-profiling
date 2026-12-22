"""MI300X FIRESTARTER: clock sweep (Freq-sweep/FIRESTARTER-MI300X-frequency) and cap sweep
(Powercap-sweep/FIRESTARTER-powercap). Power: amd-smi 1-s log of the active GPU (the column with the highest mean),
GPU-idle seconds removed (active power within 10 W of the median of the other seven GPUs), as for MI300X MD.
Throughput: FIRESTARTER DGFLOPS, as for the NVIDIA FIRESTARTER sweeps. Same fits and metrics as core.py.
Usage: python3 fs_mi300x.py <repo root>. Writes fs_mi300x.csv and numbers_fs_mi300x.json."""
import sys,os,re,json,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import fit_hinge,W_hinge,fit_perf,tau_model,model_opt,regret,clean
R=sys.argv[1]
def run(d,setting,mode):
    pl=[f for f in os.listdir(d) if f.endswith('_powerlog.csv')][0]; fo=[f for f in os.listdir(d) if f.endswith('.fsout')][0]
    L=pd.read_csv(os.path.join(d,pl)); g=L.drop(columns='Timestamp'); act=g.mean().idxmax()
    other=g.drop(columns=act).median(axis=1); busy=g[act]>other+10
    t=open(os.path.join(d,fo),errors='ignore').read(); m=re.findall(r'SGFLOPS=([0-9.]+);DGFLOPS=([0-9.]+)',t)
    return dict(mode=mode,setting=setting,gpu_col=act,power=g[act][busy].mean(),n=int(busy.sum()),nidle=int((~busy).sum()),perf=float(m[-1][1]))
rows=[]
for mode,sub in [('frequency','Freq-sweep/FIRESTARTER-MI300X-frequency'),('powercap','Powercap-sweep/FIRESTARTER-powercap')]:
    base=os.path.join(R,sub)
    for s in sorted([x for x in os.listdir(base) if x.isdigit()],key=int): rows.append(run(os.path.join(base,s),int(s),mode))
D=pd.DataFrame(rows); D.to_csv("fs_mi300x.csv",index=False)
k=D[D['mode']=='frequency'].sort_values('setting').copy(); k['gpu']='MI300X'
fa=k.setting.values.astype(float); Wa=k.power.values; Pa=k.perf.values; Ea=Wa/Pa
# Filtering as in core.clean (points within 3% of the 750 W limit; first point where power and throughput both grow
# less than 20% as fast as the clock, and all higher ones), with the plateau rule applied over the whole sweep:
# here the limit binds from about 1100 MHz on, well below 80% of the highest clock.
kept,rem=clean(k,use_frac=False); f=kept.setting.values.astype(float); W=kept.power.values; P=kept.perf.values
p=fit_hinge(f,W); q=fit_perf(f,P)
kpc=float(np.median(P[f<=1025]/f[f<=1025]))            # FLOP/s per MHz where the clock is delivered
fstar=fa[np.argmin(Ea)]; FT_MD=float(pd.read_csv('results.csv').query("gpu=='MI300X' and code!='FIRESTARTER'").ft.median())
c=D[D['mode']=='powercap'].copy(); okc=c.n>=0.5*c.n.median()   # one cap run (640 W) logged under half the usual samples: excluded
Ec=(c.power/c.perf)[okc]
out=dict(n_clock=int(len(k)),n_cap=int(okc.sum()),n_cap_excluded=int((~okc).sum()),clock_range=[int(fa.min()),int(fa.max())],cap_range=[int(c.setting.min()),int(c.setting.max())],
  kept=[int(x) for x in f],fit=p,perf_r2=q['r2'],perf_per_clock_cv_le1025=float(np.std(P[f<=1025]/f[f<=1025])/kpc),
  power_range=[float(Wa.min()),float(Wa.max())],power_ge1100=[float(Wa[fa>=1100].min()),float(Wa[fa>=1100].max())],
  perf_ge1100=[float(Pa[fa>=1100].min()),float(Pa[fa>=1100].max())],inferred_clock_ge1100=[float(Pa[fa>=1100].min()/kpc),float(Pa[fa>=1100].max()/kpc)],
  fstar=float(fstar),ft_md_median=FT_MD,fstar_over_ft_md=float(fstar/FT_MD),
  reg_default=float(regret(fa,Ea,fa.max())),reg_ft_md=float(regret(fa,Ea,FT_MD)),reg_table=float(regret(fa,Ea,1200.)),
  reg_max_above_knee=float(Ea[fa>=fstar].max()/Ea.min()-1),Wstar=float(Wa[np.argmin(Ea)]),
  capmin=int(c.setting.min()),best_cap=int(c.setting[okc][Ec.idxmin()]),cap_ratio=float(Ec.min()/Ea.min()),reach=bool(Wa[np.argmin(Ea)]>=c.setting.min()),
  save_opt=float(1-Ea.min()/Ea[-1]))
json.dump(out,open('numbers_fs_mi300x.json','w'),indent=1,default=float)
for k_,v in out.items(): print(k_,v)
