"""MI300X steady-state power and throughput (v66).

The MI300X GROMACS runs execute a fixed number of steps (200,000) and are logged by amd-smi once per second, without
clock or utilization. In 12 of the 13 runs whose throughput dips, the log shows an extra GPU-idle phase (power near the
idle level) or a gap of the host-side logger, while the median power under load follows the sweep smoothly: the GPU
held the requested clock, and a host-side stall was added to the run. For the four smaller systems (2md_start0,
FL_md1_berendsen, PI_large_test, rnanvt; runs of 50-330 s whose logs have no gaps outside such stalls) we therefore
exclude GPU-idle seconds: power is the mean over samples above idle + 0.5 (median - idle), and throughput is the work
(ns/day x wall time) divided by the number of such busy seconds. The two largest systems (eag1, stmv_pme_nvt; runs of
9-12 min) keep whole-run values: their logs have gaps of 10-56 s in every run, which cannot be classified, and they
show no dips. Applied to the clock and the cap sweeps.

Usage: python mi300x_steady.py <dataset-root>
  reads runs_all.csv (keeps a copy of the whole-run values in runs_all_wholerun.csv on the first call) and writes
  runs_all.csv with the MI300X rows replaced, and mi300x_steady.csv (per run: whole-run and steady values, idle seconds)."""
import os, re, sys, glob
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/dataset'
STEP_LIMITED = ['2md_start0', 'FL_md1_berendsen', 'PI_large_test', 'rnanvt']
TH = 0.5

if not os.path.exists('runs_all_wholerun.csv'):
    pd.read_csv('runs_all.csv').to_csv('runs_all_wholerun.csv', index=False)
U = pd.read_csv('runs_all_wholerun.csv')


def steady(pl, so):
    x = pd.read_csv(pl).power_usage.astype(float).values
    txt = open(so, errors='ignore').read()
    wall = float(re.findall(r'Time:\s+[\d.]+\s+([\d.]+)', txt)[-1]); rate = float(re.findall(r'Performance:\s+([\d.]+)', txt)[-1])
    idle = np.percentile(x, 2); med = np.median(x); busy = x >= idle + TH * (med - idle)
    return dict(power_ss=float(x[busy].mean()), perf_ss=rate * wall / busy.sum(), busy_s=int(busy.sum()), idle_s=int((~busy).sum()),
                wall=wall, power_whole=float(x.mean()), perf_whole=rate)


rows = []
for mode, sub, pat_p, pat_s in [('frequency', 'Freq-sweep/Gromacs-MI300X-frequency', '{b}__freq_{s}MHz_powerlog.csv', '{b}_freq_{s}MHz_perflog.stdout'),
                                ('powercap', 'Powercap-sweep/Gromacs-MI300X-powercap', '{b}_{s}_powerlog.csv', '{b}_{s}_perflog.stdout')]:
    for i, r in U[(U.gpu == 'MI300X') & (U['mode'] == mode)].iterrows():
        s = int(r.setting); d = f'{ROOT}/{sub}/{s}/'
        pl = d + pat_p.format(b=r.bench, s=s); so = d + pat_s.format(b=r.bench, s=s)
        if not (os.path.exists(pl) and os.path.exists(so)): continue
        v = steady(pl, so); v.update(idx=i, mode=mode, bench=r.bench, setting=s, applied=r.bench in STEP_LIMITED)
        rows.append(v)
S = pd.DataFrame(rows)
S.drop(columns='idx').to_csv('mi300x_steady.csv', index=False)
V = U.copy()
for _, v in S[S.applied].iterrows():
    V.loc[v.idx, 'power'] = v.power_ss; V.loc[v.idx, 'perf'] = v.perf_ss
V.to_csv('runs_all.csv', index=False)
print('MI300X runs:', len(S), 'steady values applied:', int(S.applied.sum()),
      '| whole-run power reproduces runs_all:', bool(np.allclose(S.power_whole.values, U.loc[S.idx, 'power'].values, rtol=1e-6)),
      '| perf reproduces:', bool(np.allclose(S.perf_whole.values, U.loc[S.idx, 'perf'].values, rtol=1e-6)))
g = S[S.applied]
print('applied runs: median idle s %.0f, max %.0f; perf_ss/perf_whole median %.3f, max %.3f' %
      (g.idle_s.median(), g.idle_s.max(), (g.perf_ss / g.perf_whole).median(), (g.perf_ss / g.perf_whole).max()))
