"""Hopper GROMACS caps down to 200 W (later runs, not in the public artifact).
Input: runs_newcaps.csv = python3 parse.py <folder with Gromacs-H100-powercap, Gromacs-H200-powercap> runs_newcaps.csv
Output: caps_hopper_gromacs_200.csv (best cap vs best clock with caps 200-700 W) and caps_hopper_pred.csv
(Theorem 2(ii) prediction: energy of the locked clock that draws the same power as the 200 W cap). figs.py adds them to Fig. 6a."""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from core import *
d = load(); R = pd.read_csv('./results.csv'); fr = d[d['mode'] == 'frequency']
N = pd.read_csv('./runs_newcaps.csv'); N = N[N['mode'] == 'powercap']
old = d[(d['mode'] == 'powercap') & (d.code == 'GROMACS')]
rows, pred = [], []
for b in sorted(N[N.gpu == 'H100'].bench.unique()):
    c_old = old[(old.gpu == 'H100') & (old.bench == b)]; c_new = N[(N.gpu == 'H100') & (N.bench == b) & (N.setting < 350) & N.power.notna()]
    c = pd.concat([c_new, c_old]).dropna(subset=['power', 'perf']).sort_values('setting')
    rr = R[(R.code == 'GROMACS') & (R.gpu == 'H100') & (R.bench == b)]
    if rr.empty or len(c) < 4: continue
    rr = rr.iloc[0]; k, _ = clean(fr[(fr.code == 'GROMACS') & (fr.gpu == 'H100') & (fr.bench == b)]); k = k.sort_values('setting')
    Ek = (k.power/k.perf).values; Ec = (c.power/c.perf).values; i = int(np.argmin(Ec))
    rows.append(dict(bench=b, capmin=c.setting.min(), Wstar=rr.Wstar, reach=rr.Wstar >= c.setting.min(), ratio_new=Ec.min()/Ek.min(),
                     ratio_old=(c_old.power/c_old.perf).min()/Ek.min(), bestcap=c.setting.values[i], power_at_200=c.power.values[0], ncap=len(c)))
    Pc = c.power.values[0]
    pred.append(dict(bench=b, Wstar=rr.Wstar, P_cap200=Pc, f_equiv=np.interp(Pc, k.power.values, k.setting.values),
                     pred=np.interp(Pc, k.power.values, Ek)/Ek.min(), meas=Ec.min()/Ek.min()))
C = pd.DataFrame(rows); P = pd.DataFrame(pred)
C.to_csv('./caps_hopper_gromacs_200.csv', index=False); P.to_csv('./caps_hopper_pred.csv', index=False)
print(C.round(3).to_string()); print(P.round(3).to_string()); print('r =', np.corrcoef(P.meas, P.pred)[0, 1])
for b, c in N[(N.gpu == 'H200') & N.power.notna()].groupby('bench'):
    c = c.sort_values('setting'); E = (c.power/c.perf).values
    print('H200', b, 'best cap', c.setting.values[np.argmin(E)], 'E(350)/Emin %.3f' % (E[-1]/E.min()))
