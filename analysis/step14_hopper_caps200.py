"""Theorem 2(ii) test on all Hopper MD workloads with caps from 200 W (AMBER and GROMACS).
Prediction: energy of the locked clock that draws the power measured under the lowest cap, over the best locked-clock energy.
Measured: best cap over best clock. Writes caps_hopper_200_all.csv."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from core import *
C = pd.read_csv('caps.csv'); d = load(); fr = d[d['mode'] == 'frequency']; cp = d[d['mode'] == 'powercap']
rows = []
for _, c in C[C.gpu.isin(['H100', 'H200']) & (C.code != 'FIRESTARTER')].iterrows():
    k, _ = clean(fr[(fr.code == c.code) & (fr.gpu == c.gpu) & (fr.bench == c.bench)]); k = k.sort_values('setting')
    s = cp[(cp.code == c.code) & (cp.gpu == c.gpu) & (cp.bench == c.bench)].dropna(subset=['power', 'perf']).sort_values('setting')
    Ek = (k.power/k.perf).values; Ec = (s.power/s.perf).values; hi = s[s.setting >= 350]
    rows.append(dict(code=c.code, gpu=c.gpu, bench=c.bench, Wstar=c.Wstar, reach=c.reach, meas=Ec.min()/Ek.min(),
                     meas350=(hi.power/hi.perf).min()/Ek.min(), pred=np.interp(s.power.values[0], k.power.values, Ek)/Ek.min()))
P = pd.DataFrame(rows); P.to_csv('caps_hopper_200_all.csv', index=False)
print('mean penalty caps>=350: %.1f %%, caps from 200 W: %.1f %%' % (100*(P.meas350.mean()-1), 100*(P.meas.mean()-1)))
u = P[~P.reach]; r, p = stats.pearsonr(u.pred, u.meas); z = np.arctanh(r); se = 1/np.sqrt(len(u)-3)
print('unreachable n=%d r=%.2f CI %s slope/intercept %s' % (len(u), r, np.tanh([z-1.96*se, z+1.96*se]).round(2), np.polyfit(100*(u.pred-1), 100*(u.meas-1), 1).round(2)))
