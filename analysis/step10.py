"""New hardware: NVIDIA B300 (raw sweeps, GROMACS PI_large_test) and AMD MI300X (published summary:
fitted power segments from the dataset's own plot, efficiency/EDP summary CSV, optimum clocks from the plot labels).
Writes numbers_newhw.json and the figure figs/fig10.pdf."""
import sys, json, glob, re, os; sys.path.insert(0, '.')
from core import *
ROOT = 'raw/newexp'; O = {}

# ----------------------------------------------------------------- B300: parse
def avgp(path, thr=85):
    v = []
    for line in open(path, errors='ignore'):
        if line.lower().startswith('timestamp'): continue
        p = line.split(',')
        if len(p) < 3: continue
        mp = re.search(r'([0-9.]+)', p[1]); mu = re.search(r'([0-9.]+)', p[2])
        if mp and mu and float(mu.group(1)) >= thr: v.append(float(mp.group(1)))
    return float(np.mean(v)) if v else np.nan
def gperf(path):
    m = re.findall(r'Performance:\s+([0-9.]+)', open(path, errors='ignore').read()); return float(m[-1]) if m else np.nan
def sweep(d):
    rows = []
    for sd in glob.glob(f'{ROOT}/{d}/*/'):
        s = int(re.sub(r'\D', '', os.path.basename(sd.rstrip('/'))))
        pl = glob.glob(sd+'*powerlog.csv'); pf = glob.glob(sd+'*perflog.stdout')
        if pl and pf: rows.append(dict(setting=s, power=avgp(pl[0]), perf=gperf(pf[0]), gpu='B300'))
    return pd.DataFrame(rows).sort_values('setting').reset_index(drop=True)
fr_ = sweep('Gromacs-B300-frequency'); cp = sweep('Gromacs-B300-Powercap'); cg = sweep('Gromacs-B300-Powercap-CUDA-GRAPH-1')
import core; core.WLIM['B300'] = 1100.
# delivered-clock ceiling: same rule as for Hopper (clean() applies the plateau scan to every GPU)
k, rm = clean(fr_)
# delivered-clock floor: the same plateau rule, scanned upward from the lowest clock (B300 accepts 120 MHz but does not deliver it)
ff, WW, PP = k.setting.values.astype(float), k.power.values, k.perf.values; drop_low = []
for i in range(1, 4):
    rf = (ff[i]-ff[i-1])/ff[i-1]; rw = (WW[i]-WW[i-1])/WW[i-1]; rp = (PP[i]-PP[i-1])/PP[i-1]
    if rw < 0.2*rf and rp < 0.2*rf: drop_low = list(range(i))
if drop_low:
    rm = pd.concat([rm, k.iloc[drop_low]]); k = k.drop(index=drop_low).reset_index(drop=True)
f, W, P = k.setting.values.astype(float), k.power.values, k.perf.values; E = W/P
p = fit_hinge(f, W); q = fit_perf(f, P); fs_ = f[np.argmin(E)]
fm = model_opt(p, q, f.min(), f.max()); Pi = p['W0']/(p['a2']*p['ft']**2) if p['a2'] > 0 else np.inf
fe5 = p['ft']*np.sqrt(1+Pi); fsq = q['c']/q['m'] if q['m'] > 0 else np.inf; Lam = p['W0']*fsq/(p['b1']*p['ft']**2)
C = p['a2']*fe5**2/W_hinge(p, fe5); EDP = W/P**2; fedp = f[np.argmin(EDP)]; fm1 = model_opt(p, q, f.min(), f.max(), n=1)
# profile interval of f_t
from scipy import stats
fsrt = np.sort(f); grid = np.arange(np.ceil(fsrt[3]/5)*5, fsrt[-3]+1e-9, 5.)
sse = np.array([fit_lin_nonneg(hinge_basis(f, g), W)[1] for g in grid]); n = len(f)
okg = grid[sse <= sse.min()*(1+stats.f.ppf(.95, 1, n-4)/(n-4))]
# extrapolation test: fit only the points up to 0.8 f*  (no point near the optimum), predict
lowm = f <= 0.8*fs_
pl_ = fit_hinge(f[lowm], W[lowm]) if lowm.sum() >= 8 else None
ql_ = fit_perf(f[lowm], P[lowm]) if lowm.sum() >= 8 else None
f_low = model_opt(pl_, ql_, f.min(), f.max()) if pl_ else np.nan
# caps
Ecap = cp.power/cp.perf; Ecg = cg.power/cg.perf
Wstar = float(np.interp(fs_, f, W)); capmin = float(cp.setting.min())
O['B300'] = dict(n_clock=int(len(fr_)), n_kept=int(len(k)), removed=[int(x) for x in rm.setting], ft=p['ft'], ft_ci=[float(okg.min()), float(okg.max())],
    W0=p['W0'], b1=p['b1'], a2=p['a2'], rmse=p['rmse'], c=q['c'], m=q['m'], r2=q['r2'], memshare=float(q['m']/tau_model(q, fs_)),
    Pi=Pi, Lam=Lam, C=C, fstar=float(fs_), f_eq5=float(fe5), f_model=fm, reg_model=regret(f, E, fm), reg_eq5=regret(f, E, min(fe5, f.max())),
    reg_ft=regret(f, E, p['ft']), reg_def=float(E[-1]/E.min()-1), f_low=f_low, reg_low=regret(f, E, f_low) if pl_ else np.nan,
    ft_low=pl_['ft'] if pl_ else np.nan, fedp=float(fedp), f_model_edp=fm1, reg_edp=float(np.interp(fm1, f, EDP)/EDP.min()-1),
    Wstar=Wstar, capmin=capmin, best_cap=float(cp.setting[Ecap.idxmin()]), Ecap_over_Eclock=float(Ecap.min()/E.min()),
    Ecapgraph_over_Eclock=float(Ecg.min()/E.min()), graph_perf_gain_uncapped=float(cg.perf[cg.setting >= 600].mean()/cp.perf[cp.setting >= 600].mean()-1),
    uncapped_power=float(cp.power[cp.setting >= 600].mean()), uncapped_perf=float(cp.perf[cp.setting >= 600].mean()),
    save_vs_uncapped=float(1-E.min()/(cp.power[cp.setting >= 600]/cp.perf[cp.setting >= 600]).mean()),
    eps_check_10pct=float(max(np.interp(0.9*fs_, f, E), np.interp(min(1.1*fs_, f.max()), f, E))/E.min()-1))

# ----------------------------------------------------------------- MI300X: reconstruction from the published plot and CSV
SEG = {  # Lin (f<=ft): P=b f + a ; Poly (f>ft): P=min(c2 f^2 + c1 f + c0, 750)   (legend of Amd-Gromacs-freq_power_model_piecewise.png)
 '2md_start0': (1300, 0.110, 209.8, -1.80e-05, 2.71e-01, 27.5), 'rnanvt': (1000, 0.101, 202.6, 1.21e-04, -1.98e-01, 368.8),
 'PI_large_test': (1500, 0.162, 211.8, 2.94e-04, -7.87e-01, 999.4), 'FL_md1_berendsen': (800, 0.175, 119.3, 8.71e-05, -1.48e-01, 323.0),
 'eag1': (1600, 0.185, 200.2, -4.33e-04, 1.92e+00, -1465.0), 'stmv_pme_nvt': (1500, 0.184, 208.7, -2.99e-04, 1.40e+00, -945.0)}
FOPT = {k: 1200 for k in SEG}                                    # max-efficiency clock labels (zplot_energy.png)
FEDP = {'2md_start0': 1400, 'rnanvt': 1400, 'PI_large_test': 1600, 'FL_md1_berendsen': 1200, 'eag1': 1500, 'stmv_pme_nvt': 1500}
FMAX = 2100.
csv = pd.read_csv(f'{ROOT}/Gromacs-MI300X/efficiency_tradeoff_gromacs.csv')
fq = csv[csv.Run_Type == 'frequency'].set_index('Benchmark'); cpm = csv[csv.Run_Type == 'powercap'].set_index('Benchmark')
grid_f = np.arange(500., 2101., 100.)
mi = []
for b, (ft0, bl, al, c2, c1, c0) in SEG.items():
    Wg = np.where(grid_f <= ft0, bl*grid_f+al, np.minimum(c2*grid_f**2+c1*grid_f+c0, 750.))
    ph = fit_hinge(grid_f, Wg)
    r = fq.loc[b]
    # performance points: max perf at FMAX, EDP point, efficiency optimum (1200 MHz)
    Pmax, Pedp, Popt = r['Max_Perf (atom-ns/day)'], r['Min_EDP_Perf (atom-ns/day)'], r['Opt_Eff_Perf (atom-ns/day)']
    if FEDP[b] != FOPT[b]:
        qf = fit_perf(np.array([FMAX, FEDP[b]]), np.array([Pmax, Pedp])); Popt_pred = 1/tau_model(qf, 1200.)
    else:
        qf = fit_perf(np.array([FMAX, 1200.]), np.array([Pmax, Popt])); Popt_pred = np.nan
    fm_ = model_opt(ph, qf, 500., FMAX); fm1_ = model_opt(ph, qf, 500., FMAX, n=1)
    Pi_ = ph['W0']/(ph['a2']*ph['ft']**2) if ph['a2'] > 0 else np.inf; fe5_ = ph['ft']*np.sqrt(1+Pi_) if np.isfinite(Pi_) else FMAX
    fs_m = qf['c']/qf['m'] if qf['m'] > 0 else np.inf; Lam_ = ph['W0']*fs_m/(ph['b1']*ph['ft']**2)
    ms = qf['m']/tau_model(qf, 1200.)
    # model energy curve (relative) and saving vs FMAX; measured saving from the CSV efficiency gain
    Em = lambda x: W_hinge(ph, x)*tau_model(qf, x)
    save_model_at_meas = 1-Em(1200.)/Em(FMAX); save_meas = 1-1/(1+r['Efficiency_Gain_to_Max_Eff (%)']/100)
    reg_model_vs_meas = Em(fm_)/Em(1200.)-1                     # <0 means the model expects a better clock than the measured one
    Wst = float(W_hinge(ph, 1200.))
    eff_ratio = r['Opt_Eff_Efficiency']/cpm.loc[b]['Opt_Eff_Efficiency']   # = E*_cap / E*_clock
    mi.append(dict(bench=b, seg_ft=ft0, ft=ph['ft'], W0=ph['W0'], b1=ph['b1'], a2=ph['a2'], rmse=ph['rmse'], Pi=Pi_, f_eq5=fe5_,
                   memshare_1200=ms, Lam=Lam_, f_model=fm_, f_model_edp=fm1_, f_meas=FOPT[b], f_edp_meas=FEDP[b],
                   perf1200_pred_err=(Popt_pred/Popt-1) if np.isfinite(Popt_pred) else np.nan, save_meas=save_meas, save_model_at_meas=save_model_at_meas,
                   model_energy_gain_vs_meas=reg_model_vs_meas, W_at_opt=Wst, capmin=400., reachable=bool(Wst >= 400.), Ecap_over_Eclock=eff_ratio))
MI = pd.DataFrame(mi); MI.to_csv('./mi300x_recon.csv', index=False)
O['MI300X'] = MI.round(5).to_dict('records')
O['MI300X_summary'] = dict(
    caps_reachable_ratio=[float(x) for x in MI[MI.reachable].Ecap_over_Eclock], caps_unreachable_ratio=[float(x) for x in MI[~MI.reachable].Ecap_over_Eclock],
    abs_err_fmodel_med=float((MI.f_model-MI.f_meas).abs().median()), abs_err_feq5_med=float((MI.f_eq5.clip(upper=FMAX)-MI.f_meas).abs().median()),
    perf_pred_err_med=float(MI.perf1200_pred_err.abs().median()), save_meas_med=float(MI.save_meas.median()), save_model_med=float(MI.save_model_at_meas.median()))
json.dump(O, open('./numbers_newhw.json', 'w'), indent=1, default=float)
print(json.dumps(O['B300'], indent=1, default=float)); print(MI.round(3).to_string()); print(json.dumps(O['MI300X_summary'], indent=1))
