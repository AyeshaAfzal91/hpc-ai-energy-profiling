"""Pi solver on the NVIDIA L40 (dataset Pi-sweep/genoa2-L40, genoa2-L40PowerCap): locked application clocks reach only
780 MHz at the full memory clock (9001 MHz), so the cap runs supply the higher clocks. Throughput is proportional to the
clock (k = perf/f from the clock sweep), so the effective clock under a cap is perf/k. Eq. (1) is fitted to all points.
The sweep at memory 405 MHz is not used: its throughput and power do not change with the requested clock.
Usage: python l40_pi.py <dataset-root>   -> numbers_l40.json, l40_pi_points.csv"""
import sys, os, re, glob, json, numpy as np, pandas as pd
ROOT = sys.argv[1]
def runs(sub, pat):
    rows = []
    for pl in glob.glob(f'{ROOT}/Pi-sweep/{sub}/*/*powerlog.csv'):
        d = os.path.dirname(pl); m = re.search(pat, os.path.basename(d))
        if not m: continue
        p = pd.read_csv(pl, skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
        W = pd.to_numeric(p['power.draw [W]'].astype(str).str.replace('W', ''), errors='coerce')
        U = pd.to_numeric(p['utilization.gpu [%]'].astype(str).str.replace('%', ''), errors='coerce')
        perf = np.nan
        for f in glob.glob(d+'/*output*'):
            mm = re.search(r'Execution time \(s\):\s*([\d.]+)', open(f).read())
            if mm: perf = 1/float(mm.group(1))
        rows.append(dict(s=int(m.group(1)), W=W[U >= 85].mean(), perf=perf))
    return pd.DataFrame(rows).dropna()
def hinge(f, W):
    best = None
    for ft in np.arange(f.min()+60, f.max()-60, 5.):
        A = np.c_[np.ones_like(f), f, np.clip(f-ft, 0, None)**2]; th, *_ = np.linalg.lstsq(A, W, rcond=None)
        if th[2] < 0: continue
        r = ((A@th-W)**2).sum()
        if best is None or r < best[0]: best = (r, ft, *th)
    r, ft, W0, b1, a2 = best; return dict(ft=float(ft), W0=float(W0), b1=float(b1), a2=float(a2), rmse=float(np.sqrt(r/len(f))))
ck_runs = runs('genoa2-L40', r'Freq9001-(\d+)'); cp = runs('genoa2-L40PowerCap', r'PowerCAP(\d+)W')
ck = ck_runs.groupby('s').agg(W=('W', 'mean'), perf=('perf', 'mean')).reset_index()
k = float((ck.perf/ck.s).median()); cv = float((ck.perf/ck.s).std()/(ck.perf/ck.s).mean())
cp['f'] = cp.perf/k; bind = cp[cp.s < 140]                       # caps below the uncapped power (138 W)
unc = cp[(cp.s >= 140) & (cp.f > 2400)]                                 # uncapped runs at the default (boost) clock
dflt = pd.DataFrame(dict(f=[unc.f.median()], W=[unc.W.median()], perf=[unc.perf.median()], src=['default']))
P = pd.concat([pd.DataFrame(dict(f=ck.s.astype(float), W=ck.W, perf=ck.perf, src='clock')),
               pd.DataFrame(dict(f=bind.f, W=bind.W, perf=bind.perf, src='cap')), dflt]).sort_values('f').reset_index(drop=True)
h = hinge(P.f.values, P.W.values); Pi = h['W0']/(h['a2']*h['ft']**2); fcb = h['ft']*np.sqrt(1+Pi)
P['E'] = P.W/P.perf; Emin = P.E.min(); I = lambda x: float(np.interp(x, P.f, P.E)/Emin-1)
rng = np.random.default_rng(0); f = P.f.values; fit = h['W0']+h['b1']*f+h['a2']*np.clip(f-h['ft'], 0, None)**2; res = P.W.values-fit; bs = []
for _ in range(200):
    hb = hinge(f, fit+rng.choice(res, len(res))); bs.append((hb['ft'], hb['ft']*np.sqrt(1+hb['W0']/(hb['a2']*hb['ft']**2))))
bs = np.array(bs)
O = dict(n_clock_runs=int(len(ck_runs)), n_clocks=int(len(ck)), clock_range=[int(ck.s.min()), int(ck.s.max())], n_cap_runs=int(len(cp)),
         cap_range=[int(cp.s.min()), int(cp.s.max())], n_cap_binding=int(len(bind)), f_eff_range=[float(bind.f.min()), float(bind.f.max())],
         perf_per_clock_cv=cv, uncapped_power=float(unc.W.median()), n_uncapped=int(len(unc)), f_default=float(unc.f.median()), fit=h, Pi=float(Pi), f_cb=float(fcb),
         ft_ci=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), fcb_ci=np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
         f_opt=float(P.f[P.E.idxmin()]), cost_at_fcb=I(fcb), cost_at_ft=I(h['ft']), cost_at_max=float(P.E.iloc[-1]/Emin-1), cost_at_780=I(780),
         band6=[float(P[P.E <= 1.06*Emin].f.min()), float(P[P.E <= 1.06*Emin].f.max())])
json.dump(O, open('numbers_l40.json', 'w'), indent=1); P.to_csv('l40_pi_points.csv', index=False); print(json.dumps(O, indent=1))
