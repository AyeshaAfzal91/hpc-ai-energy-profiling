"""STREAM (BabelStream Triad) core voltage on A40, A100, H100 and H200 from the default-clock runs
(Voltage-stdrun/Babelstream/*/default), processed exactly like the GROMACS campaigns in voltage_all.py:
settled P0 samples (clock unchanged >= 0.5 s before and 0.2 s after), joined to the nearest power sample
within 60 ms. STREAM runs have too few floor samples for their own V_min, so (V/V_min)^2 uses the median
GROMACS floor voltage of the same GPU (voltage_all_campaigns.csv).
Usage:  python stream_voltage.py <campaign-root>
Writes: stream_voltage_curve.csv (median V and (V/Vmin)^2 per GPU and clock), stream_voltage.json."""
import sys, os, glob, json, numpy as np, pandas as pd
R = sys.argv[1]; A = os.path.dirname(os.path.abspath(__file__))
FMAX = {'A40': 1740., 'A100': 1410., 'H100': 1980., 'H200': 1980.}
CAMP = pd.read_csv(f'{A}/voltage_all_campaigns.csv'); VMIN = CAMP.groupby('gpu').Vmin.median().to_dict()

def plog(stem):
    p = pd.read_csv(stem+'_powerlog.csv', skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
    ts = pd.to_datetime(p['timestamp'], format='%Y/%m/%d %H:%M:%S.%f').dt.tz_localize('Europe/Berlin')
    p['epoch'] = (ts-pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    return p.rename(columns={'clocks.current.sm [MHz]': 'f', 'power.draw [W]': 'W', 'utilization.gpu [%]': 'u', 'pstate': 'pstate'})

rows = []; out = {}
for vf in sorted(glob.glob(f'{R}/Voltage-stdrun/Babelstream/*/default/*_voltlog.csv')):
    stem = vf[:-len('_voltlog.csv')]; g = next(x for x in FMAX if x in vf.split('/')[-3])
    v = pd.read_csv(vf); v['V'] = pd.to_numeric(v.nvvdd_V, errors='coerce'); v = v.dropna(subset=['V'])
    p = plog(stem).sort_values('epoch'); seg = (p.f != p.f.shift()).cumsum()
    p['pos'] = p.groupby(seg).cumcount(); p['rev'] = p.groupby(seg).cumcount(ascending=False)
    j = pd.merge_asof(v.sort_values('epoch'), p[['epoch', 'f', 'W', 'u', 'pstate', 'pos', 'rev']], on='epoch',
                      direction='nearest', tolerance=0.06).dropna(subset=['f'])
    j['pstate'] = j.pstate.astype(str).str.strip(); S = j[(j.pstate == 'P0') & (j.pos >= 5) & (j.rev >= 2)]
    for f, d in S.groupby('f'):
        rows.append(dict(gpu=g, f=float(f), n=int(len(d)), u=float(d.u.median()), V=float(d.V.median()),
                         W=float(d.W.median()), phiV=float((d.V.median()/VMIN[g])**2)))
    hi = S[(S.f == FMAX[g]) & (S.u >= 85)]
    out[g] = dict(n_fmax=int(len(hi)), V_fmax=float(hi.V.median()), W_fmax=float(hi.W.median()), Vmin_gromacs=float(VMIN[g]),
                  phiV_fmax=float((hi.V.median()/VMIN[g])**2))
C = pd.DataFrame(rows); C.to_csv(f'{A}/stream_voltage_curve.csv', index=False)
json.dump(out, open(f'{A}/stream_voltage.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print(C.to_string())
