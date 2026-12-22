"""v63 analyses on existing data, answering the reviews (no new measurements).
 (1) Two-point check: sensitivity of the table-with-check overhead to the switch threshold (50-300 MHz),
     and the two-point clock for AMBER TRPCage on the H200 (Table V).
 (2) Held-out window centred on the per-GPU table value (no knowledge of the target's optimum).
 (3) Cubic term of Eq. (2): optimum with W0+b1 f+a2 x^2+(a2/ft) x^3, x=(f-ft)+, against Eq. (1), per GPU.
 (4) Baselines: CPU formula with a floor-free quadratic fit; lock at f_t; one fixed fraction of f_max
     (leave-one-GPU-out on NVIDIA MD).
Usage: python review_v63.py   -> numbers_v63.json"""
import os, sys, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from core import load, clean, fit_hinge, fit_perf, energy_curve, model_opt, regret, W_hinge
from scipy.optimize import minimize_scalar

d = load(); fr = d[d['mode'] == 'frequency']; R = pd.read_csv('results.csv')
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, _ = clean(s); f = k.setting.values.astype(float); W = k.power.values; P = k.perf.values
    fe, E = energy_curve(k); S[(code, gpu, bench)] = dict(f=f, W=W, P=P, E=np.asarray(E), p=fit_hinge(f, W), q=fit_perf(f, P))
O = {}
md = R[R.code != 'FIRESTARTER'].copy()

# (1) two-point and table clocks, then the check at several thresholds
rows = []
for idx, row in md.iterrows():
    oth = md[(md.gpu == row.gpu) & (md.index != idx)]
    if len(oth) < 2: continue
    fto = oth.ft.median(); kap = (oth.a2/oth.b1).median(); v = S[(row.code, row.gpu, row.bench)]; f, W, P, E = v['f'], v['W'], v['P'], v['E']
    i1 = np.argmin(np.abs(f-0.55*fto)); i2 = np.argmin(np.abs(f-0.9*fto))
    if i1 == i2: i2 = min(i2+1, len(f)-1)
    f1, f2 = f[i1], f[i2]; b1 = (W[i2]-W[i1])/(f2-f1); W0 = W[i1]-b1*f1
    t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f1-1/f2); m = t1-c/f1
    if m < 0: m = 0.; c = np.mean([t1*f1, t2*f2])
    fh = model_opt(dict(W0=W0, b1=b1, a2=kap*b1, ft=fto), dict(c=c, m=m), f.min(), f.max())
    ftab = oth.fstar.median()
    # (2) held-out window centred on the table value
    mask = np.abs(f-ftab) > 0.2*ftab; nb = (f[mask] < ftab).sum(); na = (f[mask] > ftab).sum(); rho = np.nan
    if nb >= 3 and na >= 3 and mask.sum() >= 8:
        ph = fit_hinge(f[mask], W[mask]); qh = fit_perf(f[mask], P[mask]); rho = regret(f, E, model_opt(ph, qh, f.min(), f.max()))
    rows.append(dict(code=row.code, gpu=row.gpu, bench=row.bench, f2pt=fh, ftab=ftab, fstar=row.fstar,
                     r2pt=regret(f, E, fh), rtab=regret(f, E, ftab), r_ho_tab=rho, nvidia=row.gpu != 'MI300X'))
T = pd.DataFrame(rows); Tn = T[T.nvidia]
O['check'] = {str(th): dict(mean=float(100*np.where(np.abs(Tn.f2pt-Tn.ftab) > th, Tn.r2pt, Tn.rtab).mean()),
                            max=float(100*np.where(np.abs(Tn.f2pt-Tn.ftab) > th, Tn.r2pt, Tn.rtab).max()),
                            switched=int((np.abs(Tn.f2pt-Tn.ftab) > th).sum())) for th in [50, 100, 150, 200, 250, 300]}
trp = T[(T.gpu == 'H200') & (T.bench == 'TRPCage')].iloc[0]
O['trpcage_h200'] = dict(f2pt=float(trp.f2pt), ftab=float(trp.ftab), fstar=float(trp.fstar), r2pt=float(trp.r2pt), rtab=float(trp.rtab))
x = T.r_ho_tab.dropna(); O['heldout_at_table'] = dict(n=int(len(x)), mean=float(100*x.mean()), n_nvidia=int(T[T.nvidia].r_ho_tab.notna().sum()),
                                                      mean_nvidia=float(100*T[T.nvidia].r_ho_tab.dropna().mean()))

# (3) cubic term
def opt_cubic(p, q, lo, hi):
    def E(f):
        x = max(f-p['ft'], 0.); return (p['W0']+p['b1']*f+p['a2']*x*x+(p['a2']/p['ft'])*x**3)*(q['c']/f+q['m'])
    g = np.linspace(lo, hi, 4000); return g[np.argmin([E(v) for v in g])]
cub = []
for (code, gpu, bench), v in S.items():
    if code == 'FIRESTARTER': continue
    f = v['f']; f0 = model_opt(v['p'], v['q'], f.min(), f.max()); f3 = opt_cubic(v['p'], v['q'], f.min(), f.max())
    cub.append(dict(gpu=gpu, shift=f3-f0, rel=(f3-f0)/f0, cost=regret(f, v['E'], f3)-regret(f, v['E'], f0)))
C = pd.DataFrame(cub)
O['cubic'] = {g: dict(median_shift=float(c['shift'].median()), min=float(c['shift'].min()), median_rel=float(c.rel.median()), n=int(len(c)))
              for g, c in C.groupby('gpu')}
O['cubic_all'] = dict(median_abs_shift=float(C['shift'].abs().median()), mean_abs_shift=float(C['shift'].abs().mean()))

# (4) baselines
cpu = []
for (code, gpu, bench), v in S.items():
    f, W, E = v['f'], v['W'], v['E']; X = np.c_[np.ones_like(f), f, f*f]; beta, *_ = np.linalg.lstsq(X, W, rcond=None)
    W0, b1, a2 = beta
    fc = np.sqrt(W0/a2) if (a2 > 0 and W0 > 0) else f.max(); cpu.append(dict(gpu=gpu, code=code, r=regret(f, E, np.clip(fc, f.min(), f.max())), ok=bool(a2 > 0 and W0 > 0)))
Cp = pd.DataFrame(cpu); O['cpu_floorfree'] = dict(mean=float(100*Cp.r.mean()), n=int(len(Cp)), n_valid=int(Cp.ok.sum()))
O['lock_ft_insample'] = float(100*R.reg_ft.mean())
nv = md[md.gpu.isin(['A40', 'A100', 'H100', 'H200'])]; fmax = {g: S[(r.code, r.gpu, r.bench)]['f'].max() for g, r in []} if False else None
grid = np.linspace(0.35, 1.0, 66); res = []
def reg_frac(row, x):
    v = S[(row.code, row.gpu, row.bench)]; f = v['f']; return regret(f, v['E'], x*f.max())
for g in ['A40', 'A100', 'H100', 'H200']:
    train = nv[nv.gpu != g]; test = nv[nv.gpu == g]
    xb = grid[np.argmin([np.mean([reg_frac(r, x) for _, r in train.iterrows()]) for x in grid])]
    res += [dict(gpu=g, x=xb, r=reg_frac(r, xb)) for _, r in test.iterrows()]
F = pd.DataFrame(res); O['fixed_fraction_logo'] = dict(mean=float(100*F.r.mean()), max=float(100*F.r.max()), fractions={g: float(x) for g, x in F.groupby('gpu').x.first().items()})
json.dump(O, open('numbers_v63.json', 'w'), indent=1); print(json.dumps(O, indent=1))
