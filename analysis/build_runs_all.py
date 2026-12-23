"""Unified run table: the public artifact (runs.csv, A40-H200) plus the additional GROMACS sweeps on B300 and MI300X
and the GROMACS caps down to 200 W on H100 and H200. Same columns as runs.csv; writes runs_all.csv.
Power: nvidia-smi samples with utilization >= 85 % (NVIDIA, as in the artifact); amd-smi logs have no utilization field,
so MI300X power is the mean over each log (this reproduces the MI300X dataset's own summary exactly)."""
import os, re, glob, json
import numpy as np, pandas as pd
A = '.'
art = pd.read_csv(f'{A}/runs.csv')


def nv_power(path, thr=85.):
    v, allp = [], []
    for line in open(path, errors='ignore'):
        if line.lower().startswith('timestamp'): continue
        p = line.split(',')
        if len(p) < 3: continue
        mp = re.search(r'([0-9.]+)', p[1]); mu = re.search(r'([0-9.]+)', p[2])
        if mp and mu:
            allp.append(float(mp.group(1)))
            if float(mu.group(1)) >= thr: v.append(float(mp.group(1)))
    return (float(np.mean(v)) if v else np.nan), len(v), (max(allp) if allp else np.nan)


def amd_power(path):
    d = pd.read_csv(path); w = pd.to_numeric(d['power_usage'], errors='coerce').dropna()
    return float(w.mean()), int(len(w)), float(w.max())


def gperf(path):
    m = re.findall(r'Performance:\s+([0-9.]+)', open(path, errors='ignore').read()) if os.path.exists(path) else []
    return float(m[-1]) if m else np.nan


rows = []
# --- B300 (GROMACS PI_large_test): clock sweep, cap sweep, cap sweep with CUDA graphs
for d, mode in [('Gromacs-B300-frequency', 'frequency'), ('Gromacs-B300-Powercap', 'powercap'), ('Gromacs-B300-Powercap-CUDA-GRAPH-1', 'powercap_graph')]:
    for sd in glob.glob(f'raw/newexp/{d}/*/'):
        s = int(re.sub(r'\D', '', os.path.basename(sd.rstrip('/'))))
        pl = glob.glob(sd + '*powerlog.csv'); pf = glob.glob(sd + '*perflog.stdout')
        if pl and pf:
            pw, n, mx = nv_power(pl[0])
            rows.append(dict(code='GROMACS', gpu='B300', mode=mode, bench='PI_large_test', setting=s, power=pw, perf=gperf(pf[0]), n=n, maxp=mx, job='', prec='gmx', dir=d))
# --- MI300X (six GROMACS benchmarks): clock and cap sweeps
R3 = 'raw/newexp3'
for f in sorted(int(x) for x in os.listdir(f'{R3}/Gromacs-MI300X-frequency') if x.isdigit()):
    for pl in glob.glob(f'{R3}/Gromacs-MI300X-frequency/{f}/*__freq_{f}MHz_powerlog.csv'):
        b = os.path.basename(pl).split('__freq_')[0]; pw, n, mx = amd_power(pl)
        rows.append(dict(code='GROMACS', gpu='MI300X', mode='frequency', bench=b, setting=f, power=pw, perf=gperf(f'{R3}/Gromacs-MI300X-frequency/{f}/{b}_freq_{f}MHz_perflog.stdout'),
                         n=n, maxp=mx, job='', prec='gmx', dir='Gromacs-MI300X-frequency'))
for c in sorted(int(x) for x in os.listdir(f'{R3}/Gromacs-MI300X-powercap') if x.isdigit()):
    for pl in glob.glob(f'{R3}/Gromacs-MI300X-powercap/{c}/*_{c}_powerlog.csv'):
        b = os.path.basename(pl)[:-len(f'_{c}_powerlog.csv')]; pw, n, mx = amd_power(pl)
        rows.append(dict(code='GROMACS', gpu='MI300X', mode='powercap', bench=b, setting=c, power=pw, perf=gperf(f'{R3}/Gromacs-MI300X-powercap/{c}/{b}_{c}_perflog.stdout'),
                         n=n, maxp=mx, job='', prec='gmx', dir='Gromacs-MI300X-powercap'))
# --- Hopper GROMACS caps below 350 W (H100: 200-340 W; the 350 W files duplicate the artifact) and H200 (200-350 W)
# runs_newcaps4.csv = parse.py on the Hopper cap campaign (AMBER and GROMACS, 200 W upward); files at >= 350 W
# duplicate the artifact byte for byte, except the GROMACS H200 caps, which the artifact lacks
low = pd.read_csv(f'{A}/runs_newcaps4.csv'); low = low[low['mode'] == 'powercap']
low = low[(low.setting < 350) | ((low.code == 'GROMACS') & (low.gpu == 'H200'))].copy(); low['dir'] = low['dir'] + '-low'
# --- H200 GROMACS clock sweep (six benchmarks, 345-1770 MHz; dataset Freq-sweep/Gromacs-H200-frequency/3201-<clock>/).
# The artifact folder of the same name duplicates AMBER and is dropped in core.load(); these runs get their own dir label.
RH = 'raw/Freq-sweep/Gromacs-H200-frequency'
if os.path.isdir(RH):
    for sd in sorted(os.listdir(RH)):
        f = int(sd.split('-')[1])
        for pl in glob.glob(f'{RH}/{sd}/*_powerlog.csv'):
            b = os.path.basename(pl).split(f'_{sd}')[0]; outs = glob.glob(f'{RH}/{sd}/{b}_{sd}*.out')
            pw, n, mx = nv_power(pl)
            rows.append(dict(code='GROMACS', gpu='H200', mode='frequency', bench=b, setting=f, power=pw, perf=gperf(outs[0]) if outs else np.nan,
                             n=n, maxp=mx, job='', prec='gmx', dir='Gromacs-H200-frequency-gmx'))
else:   # pre-parsed copy of the same runs
    rows.extend(pd.read_csv(f'{A}/h200_gromacs_freq.csv').to_dict('records'))
U = pd.concat([art, pd.DataFrame(rows), low], ignore_index=True)
U.to_csv(f'{A}/runs_all.csv', index=False)
print(U.groupby(['gpu', 'mode']).size().to_string()); print('total rows', len(U))
