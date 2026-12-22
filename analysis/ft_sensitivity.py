"""Sensitivity of the fitted transition frequency f_t (Section V-A, RQ1, "The transition frequency is a property of the GPU").
For each of the 79 fitted clock sweeps (runs_all.csv, filtered with core.clean, as in results.csv):
  1. search grid: Eq. (1) fitted with a 1, 5 (paper) and 10 MHz grid for f_t; change of f_t, of the full-model optimum
     (Eq. (3) with the fitted performance model) and of its energy overhead;
  2. leave-one-point-out (jackknife): Eq. (1) refitted without each point; spread of f_t (max - min) per sweep; for the
     sweeps with at most five points on one side of f_t, also the largest full-model overhead over the refits.
Writes ft_grid_sensitivity.csv, ft_jackknife.csv and numbers_ft_sensitivity.json; prints the numbers quoted in the paper.
Usage: python3 ft_sensitivity.py   (run in analysis/, after build_runs_all.py / mi300x_steady.py and step1)"""
import os, sys, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from core import load, clean, fit_hinge, fit_perf, model_opt, regret

d = load(); fr = d[d['mode'] == 'frequency']; R = pd.read_csv('results.csv')
def opt_overhead(f, W, P, E, step=5., n=20001):
    p = fit_hinge(f, W, step=step); q = fit_perf(f, P)
    fm = model_opt(p, q, f.min(), f.max(), grid=np.linspace(f.min(), f.max(), n))
    return p, fm, regret(f, E, fm)

grid, jack = [], []
for key, s in fr.groupby(['code', 'gpu', 'bench']):
    r = R[(R.code == key[0]) & (R.gpu == key[1]) & (R.bench == key[2])]
    if not len(r): continue                       # only the 79 fitted sweeps (MI300X FIRESTARTER is analyzed separately)
    k, _ = clean(s); f = k.setting.values.astype(float); W = k.power.values; P = k.perf.values; E = W/P
    g = dict(code=key[0], gpu=key[1], bench=key[2], ft_results=float(r.ft.iloc[0]), step=float(np.median(np.diff(np.sort(f)))))
    for st in (1., 5., 10.):
        p, fm, reg = opt_overhead(f, W, P, E, step=st)
        g[f'ft{int(st)}'] = p['ft']; g[f'fm{int(st)}'] = fm; g[f'reg{int(st)}'] = reg
        if st == 5.: g['nbelow'] = int((f < p['ft']).sum()); g['nabove'] = int((f > p['ft']).sum())
    g['min_side'] = min(g['nbelow'], g['nabove']); grid.append(g)
    fts, regs = [], []
    for i in range(len(f)):
        m = np.arange(len(f)) != i
        if g['min_side'] <= 5:                    # full refit (power and performance) only where few points lie on one side
            p = fit_hinge(f[m], W[m]); q = fit_perf(f[m], P[m])
            fm = model_opt(p, q, f.min(), f.max(), grid=np.linspace(f.min(), f.max(), 8001)); regs.append(regret(f, E, fm))
        else:
            p = fit_hinge(f[m], W[m])
        fts.append(p['ft'])
    jack.append(dict(code=key[0], gpu=key[1], bench=key[2], min_side=g['min_side'], step=g['step'], ft=g['ft5'],
                     ft_lo=min(fts), ft_hi=max(fts), spread=max(fts)-min(fts), reg=g['reg5'],
                     reg_max_jack=max(regs) if regs else np.nan))
T = pd.DataFrame(grid); J = pd.DataFrame(jack)
T.to_csv('ft_grid_sensitivity.csv', index=False); J.to_csv('ft_jackknife.csv', index=False)
few = J[J.min_side <= 5]
N = dict(n_sweeps=len(T), ft5_matches_results=float((T.ft5 == T.ft_results).mean()),
         grid1_dft_max=float((T.ft1-T.ft5).abs().max()), grid1_dfm_max=float((T.fm1-T.fm5).abs().max()),
         overhead_mean_grid1=float(T.reg1.mean()), overhead_mean_grid5=float(T.reg5.mean()), overhead_mean_grid10=float(T.reg10.mean()),
         jack_spread_median=float(J.spread.median()), jack_spread_median_steps=float((J.spread/J.step).median()),
         n_few_side=len(few), few_side_spread_max=float(few.spread.max()), few_side_reg_max=float(few.reg_max_jack.max()),
         few_side=[f"{a} {b} {c}" for a, b, c in zip(few.code, few.gpu, few.bench)])
json.dump(N, open('numbers_ft_sensitivity.json', 'w'), indent=1)
for k_, v in N.items(): print(k_, v)
