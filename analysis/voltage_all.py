"""Voltage test of the power model (Section III-A) on four NVIDIA GPUs (A40, A100, H100, H200).
Extends voltage_a40.py from one GPU to four and compares the curvature implied by the core voltage
with the curvature fitted from the clock sweeps.
Inputs: <campaign-root>/Voltage-stdrun/{Gromacs,Babelstream}/*/default/*_{voltlog,powerlog}.csv
        fits.csv (per-sweep fits), numbers_ext.json (hierarchical fits, 'hier').
Usage:  python voltage_all.py <campaign-root> <outdir>
Writes: voltage_all_numbers.json, voltage_all_curve.csv (median (V/Vmin)^2 per GPU, campaign and clock)."""
import sys, os, glob, json, numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
A = os.path.dirname(os.path.abspath(__file__))
HIER = json.load(open(f'{A}/numbers_ext.json'))['hier']
FITS = pd.read_csv(f'{A}/fits.csv')
FMAX = {'A40': 1740., 'A100': 1410., 'H100': 1980., 'H200': 1980.}     # highest clock reached under load
GPUS = list(FMAX)

def plog(stem):
    p = pd.read_csv(stem+'_powerlog.csv', skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
    ts = pd.to_datetime(p['timestamp'], format='%Y/%m/%d %H:%M:%S.%f').dt.tz_localize('Europe/Berlin')
    p['epoch'] = (ts-pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    return p.rename(columns={'clocks.current.sm [MHz]': 'f', 'power.draw [W]': 'W', 'utilization.gpu [%]': 'u',
                             'temperature.gpu': 'T'})

# ---- join every voltage sample with the nearest power-log sample (<= 60 ms)
J = []
for vf in sorted(glob.glob(f'{R}/Voltage-stdrun/*/*/default/*_voltlog.csv')):
    stem = vf[:-len('_voltlog.csv')]; camp = vf.split('/')[-3]
    if not os.path.exists(stem+'_powerlog.csv'): continue
    v = pd.read_csv(vf); v['V'] = pd.to_numeric(v.nvvdd_V, errors='coerce'); v = v.dropna(subset=['V'])
    if v.empty: continue
    p = plog(stem).sort_values('epoch')
    seg = (p.f != p.f.shift()).cumsum()                            # samples since / until the last clock change
    p['pos'] = p.groupby(seg).cumcount(); p['rev'] = p.groupby(seg).cumcount(ascending=False)
    j = pd.merge_asof(v.sort_values('epoch'), p[['epoch', 'f', 'W', 'u', 'T', 'pstate', 'pos', 'rev']],
                      on='epoch', direction='nearest', tolerance=0.06).dropna(subset=['f'])
    j['gpu'] = next(g for g in GPUS if g in camp); j['camp'] = camp; J.append(j)
J = pd.concat(J); J['pstate'] = J.pstate.astype(str).str.strip()
# settled samples: P0, clock unchanged for >= 0.5 s before and 0.2 s after (voltage lags clock changes)
S = J[(J.pstate == 'P0') & (J.pos >= 5) & (J.rev >= 2)].copy()

# ---- per campaign: floor voltage (lowest clocks, <= 450 MHz) and loaded voltage at the highest clock
rows = []
for camp, d in S.groupby('camp'):
    g = d.gpu.iloc[0]; fm = FMAX[g]
    lo = d[d.f <= 450]; hi = d[(d.f == fm) & (d.u >= 85)]
    if len(lo) < 5 or len(hi) < 20: continue                        # BabelStream: too few floor samples
    rows.append(dict(gpu=g, camp=camp, n_floor=len(lo), n_max=len(hi), Vmin=float(lo.V.median()),
                     Vmax=float(hi.V.median()), T_max=float(hi['T'].median())))
C = pd.DataFrame(rows); C['phiV'] = (C.Vmax/C.Vmin)**2

# ---- model predictions of the dynamic-power factor at f_max
#   hinge (Eq. 1), activity part:  1 + kappa (f-ft)^2/f      (hierarchical kappa, ft)
#   per sweep, total curvature:    1 + (a2/b1)(f-ft)^2/f    (MD sweeps of the GPU)
#   physical form (Appendix):      (V/Vmin)^2 = 1 + g2 (f-ft)^2  ->  g2 implied by the voltage
out = {}
for g in GPUS:
    h = HIER[g]['hinge']; ph = HIER[g]['phys']; fm = FMAX[g]; c = C[C.gpu == g]
    md = FITS[(FITS.gpu == g) & (FITS.code != 'FIRESTARTER')]
    phiM = 1+(md.a2/md.b1)*np.clip(fm-md.ft, 0, None)**2/fm
    phiK = 1+h['s']*(fm-h['ft'])**2/fm
    g2V = (c.phiV-1)/(fm-ph['ft'])**2
    kapV = (c.phiV-1)*fm/(fm-h['ft'])**2
    out[g] = dict(fmax=fm, campaigns=c.camp.tolist(), n_floor=c.n_floor.tolist(), n_max=c.n_max.tolist(),
                  Vmin=c.Vmin.tolist(), Vmax=c.Vmax.tolist(), phiV=c.phiV.tolist(), phiV_mean=float(c.phiV.mean()),
                  phiK=float(phiK), ratio_V_over_K=float(c.phiV.mean()/phiK),
                  phiM_med=float(phiM.median()), phiM_lo=float(phiM.min()), phiM_hi=float(phiM.max()), n_md=int(len(md)),
                  kappa_power=float(h['s']), kappa_voltage=float(kapV.mean()), ft_hinge=float(h['ft']),
                  g2_power=float(ph['s']), g2_voltage=float(g2V.mean()), ft_phys=float(ph['ft']))

# ---- A100 and A40: transition frequency from the voltage alone (clock ramps at run start and power-limited clocks)
#   fit (V/Vmin)^2 = 1 + g2 (f-ft)_+^2 to the per-clock medians (>= 5 settled samples), Vmin from <= 450 MHz
curve = []
for (g, camp), d in S.groupby(['gpu', 'camp']):
    if camp.startswith('Babelstream'): continue
    Vmin = float(d[d.f <= 450].V.median())
    k = d.groupby('f').agg(V=('V', 'median'), n=('V', 'size'), u=('u', 'median')).reset_index()
    k = k[k.n >= 5]; k['phiV'] = (k.V/Vmin)**2; k['gpu'] = g; k['camp'] = camp; curve.append(k)
curve = pd.concat(curve)
for g in ('A100', 'A40'):
    k = curve[(curve.gpu == g) & (curve.f > 450)]
    best = None
    for ft in np.arange(700., 1400., 5.):
        x = np.clip(k.f.values-ft, 0, None)**2; y = k.phiV.values-1
        if (x > 0).sum() < 3: continue
        g2 = float(x@y/(x@x)); sse = float(((y-g2*x)**2).sum())
        if best is None or sse < best[2]: best = (ft, g2, sse)
    out[g]['ft_voltage_fit'] = best[0]; out[g]['g2_voltage_fit'] = best[1]
    out[g]['n_clocks_voltage_fit'] = int(len(k))
# voltage just above f_t on A100 (quadratic onset, no kink): relative excess over the floor
a = curve[(curve.gpu == 'A100') & (curve.f.between(1090, 1150))]
out['A100']['V_excess_1095_1140'] = float((a.phiV.max())**0.5-1)
out['summary'] = dict(ratio_range=[min(out[g]['ratio_V_over_K'] for g in GPUS), max(out[g]['ratio_V_over_K'] for g in GPUS)],
                      g2_ratio_range=[min(out[g]['g2_voltage']/out[g]['g2_power'] for g in GPUS),
                                      max(out[g]['g2_voltage']/out[g]['g2_power'] for g in GPUS)],
                      n_samples_settled=int(len(S)), n_samples_settled_gromacs=int((~S.camp.str.startswith('Babelstream')).sum()), n_campaigns=int(len(C)),
                      Vmax_diff_same_node_A100=float(np.ptp(C[C.gpu == 'A100'].Vmax)),
                      phiV_diff_same_node_A100=float(np.ptp(C[C.gpu == 'A100'].phiV)))
json.dump(out, open(f'{OUT}/voltage_all_numbers.json', 'w'), indent=1)
curve.to_csv(f'{OUT}/voltage_all_curve.csv', index=False); C.to_csv(f'{OUT}/voltage_all_campaigns.csv', index=False)
print(C.round(3).to_string())
for g in GPUS: print(g, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[g].items() if not isinstance(v, list)})
print(out['summary'])
