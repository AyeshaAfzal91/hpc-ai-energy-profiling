"""Voltage test of the power model (Section III-A) on the A40, and energy-counter check of nvidia-smi power.
Inputs: default-clock GROMACS runs with voltage/energy telemetry (Gromacs/Gromacs-<GPU>-Voltage/{default,run1}/).
Usage: python voltage_a40.py <campaign-root> <results.csv> <outdir>"""
import sys, os, glob, re, json, numpy as np, pandas as pd
R, RES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FT_HIER, KAPPA = 1141.0, 3.6e-3          # A40 hierarchical fit (Table VII)

def plog(stem):
    p = pd.read_csv(stem+'_powerlog.csv', skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
    ts = pd.to_datetime(p['timestamp'], format='%Y/%m/%d %H:%M:%S.%f').dt.tz_localize('Europe/Berlin')
    p['epoch'] = (ts-pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    p = p.rename(columns={'clocks.current.sm [MHz]': 'f', 'power.draw [W]': 'W', 'utilization.gpu [%]': 'u'})
    p['stable'] = (p.f.shift(1) == p.f) & (p.f.shift(-1) == p.f)
    return p

# ---- voltage
J = []
for vf in glob.glob(f'{R}/Gromacs/Gromacs-A40-Voltage/*/*_voltlog.csv'):
    stem = vf[:-len('_voltlog.csv')]; b = os.path.basename(stem).replace('_default', '')
    v = pd.read_csv(vf); v['V'] = pd.to_numeric(v.nvvdd_V, errors='coerce')
    p = plog(stem)
    j = pd.merge_asof(v.dropna(subset=['V']).sort_values('epoch'), p[['epoch', 'f', 'pstate', 'stable']].sort_values('epoch'),
                      on='epoch', direction='nearest', tolerance=0.06).dropna(subset=['f'])
    j['bench'] = b; J.append(j)
J = pd.concat(J); J = J[J.stable & (J.pstate.astype(str).str.strip() == 'P0')]
floor = J[(J.f >= 1000) & (J.f <= 1145)]
Vmin = float(floor.V.median())
res = pd.read_csv(RES); fa = res[(res.gpu == 'A40') & (res.code == 'GROMACS')].set_index('bench')
K = J[J.f >= 1440].groupby(['bench', 'f']).V.agg(['median', 'size']).reset_index(); K = K[K['size'] >= 20]
K['phiV'] = (K['median']/Vmin)**2
K['phiM'] = [1+(fa.loc[b].a2/fa.loc[b].b1)*max(f-fa.loc[b].ft, 0)**2/f for b, f in zip(K.bench, K.f)]
K['phiK'] = [1+KAPPA*max(f-FT_HIER, 0)**2/f for f in K.f]
bins = [1500, 1560, 1620, 1680, 1745]
B = K.groupby(pd.cut(K.f, bins)).agg(phiV=('phiV', 'median'), phiM=('phiM', 'median'), phiK=('phiK', 'median'), n=('size', 'sum'))
B['V_over_K'] = B.phiV/B.phiK
curve = J[J.f >= 1440].groupby('f').V.agg(['median', 'size']); curve = curve[curve['size'] >= 20]

# ---- energy counter vs integrated 100 ms power (MD default runs)
C = []
for ef in glob.glob(f'{R}/Gromacs/*/default/*_energy.csv'):
    if os.path.getsize(ef) == 0: continue
    stem = ef[:-len('_energy.csv')]; e = pd.read_csv(ef)
    if len(e) < 100: continue                    # complete 5-min runs only
    p = plog(stem); t0, t1 = e.epoch.iloc[0], e.epoch.iloc[-1]
    q = p[(p.epoch >= t0) & (p.epoch <= t1)]
    Ei = np.trapezoid(q.W, q.epoch)*(t1-t0)/(q.epoch.iloc[-1]-q.epoch.iloc[0])
    C.append(dict(gpu=re.search(r'(A40|A100|H100|H200)', stem).group(1), bench=os.path.basename(stem), dev=Ei/((e.energy_mJ.iloc[-1]-e.energy_mJ.iloc[0])/1e3)-1))
C = pd.DataFrame(C)
N = dict(Vmin=Vmin, n_floor=int(len(floor)), floor_clocks=sorted(floor.f.unique().tolist()),
         V_at_1740=float(J[J.f == 1740].V.median()), V_1440_1560=float(J[(J.f >= 1440) & (J.f <= 1560)].V.median()),
         bins={str(k): {c: float(B.loc[k, c]) for c in B.columns} for k in B.index},
         counter_n=int(len(C)), counter_med=float(C.dev.median()), counter_absmax=float(C.dev.abs().max()),
         counter_n_within_0p3=int((C.dev.abs() <= 0.003).sum()), counter_gpus=sorted(C.gpu.unique().tolist()))
json.dump(N, open(f'{OUT}/voltage_numbers.json', 'w'), indent=1)
K.to_csv(f'{OUT}/voltage_phi_points.csv', index=False); curve.to_csv(f'{OUT}/voltage_curve.csv')
print(json.dumps(N, indent=1)); print(C.round(4).to_string())
