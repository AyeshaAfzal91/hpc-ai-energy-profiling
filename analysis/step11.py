"""MI300X with per-clock throughput (GROMACS logs) and per-clock power digitized from the dataset's own plot
(exact CSV power substituted at the three summary clocks). Same pipeline as for the NVIDIA GPUs.
Writes numbers_mi300x.json, mi300x_sweeps.csv and figs/fig10.pdf (updated)."""
import sys, json; sys.path.insert(0, '.')
from core import *
import core
from hier import fit as hfit, grids, W_of
core.WLIM['MI300X'] = 750.
P = {b: {int(k): v for k, v in d.items()} for b, d in json.load(open('./mi300x_perf.json')).items()}
D = {b: {int(k): v for k, v in d.items()} for b, d in json.load(open('./mi300x_power_digitized.json')).items()}
csv = pd.read_csv('raw/newexp/Gromacs-MI300X/efficiency_tradeoff_gromacs.csv'); fq = csv[csv.Run_Type == 'frequency'].set_index('Benchmark')
cpm = csv[csv.Run_Type == 'powercap'].set_index('Benchmark')
# exact power at the three summary points (identified by matching throughput)
for b in D:
    r = fq.loc[b]; clks = sorted(P[b]); cmax = max(clks, key=lambda c: P[b][c]); atoms = r['Max_Perf (atom-ns/day)']/P[b][cmax]
    for pc, ec in [('Max_Perf (atom-ns/day)', 'Max_Perf_Efficiency'), ('Opt_Eff_Perf (atom-ns/day)', 'Opt_Eff_Efficiency'), ('Min_EDP_Perf (atom-ns/day)', 'Min_EDP_Efficiency')]:
        c = min(clks, key=lambda c: abs(P[b][c]-r[pc]/atoms)); D[b][c] = r[pc]/r[ec]
O = {}; rows = []; SW = {}
def outlier_mask(f, Pf):
    """drop single points whose throughput is >10 % below the linear interpolation of their neighbours"""
    keep = np.ones(len(f), bool)
    for i in range(1, len(f)-1):
        ref = Pf[i-1]+(Pf[i+1]-Pf[i-1])*(f[i]-f[i-1])/(f[i+1]-f[i-1])
        if Pf[i] < 0.9*ref: keep[i] = False
    return keep
for b in D:
    df = pd.DataFrame(dict(setting=sorted(P[b]), power=[D[b][c] for c in sorted(P[b])], perf=[P[b][c] for c in sorted(P[b])], gpu='MI300X'))
    for variant in ('all', 'no_outliers'):
        d0 = df.copy()
        if variant == 'no_outliers':
            d0 = d0[outlier_mask(d0.setting.values.astype(float), d0.perf.values)].reset_index(drop=True)
        k, rm = clean(d0); f, W, Pf = k.setting.values.astype(float), k.power.values, k.perf.values; E = W/Pf
        fullE = (df.power/df.perf).values; fall = df.setting.values.astype(float)          # ground truth on all measured points
        fs_ = fall[np.argmin(fullE)]
        p = fit_hinge(f, W); q = fit_perf(f, Pf); fm = model_opt(p, q, f.min(), f.max())
        Pi = p['W0']/(p['a2']*p['ft']**2) if p['a2'] > 0 else np.inf; fe5 = p['ft']*np.sqrt(1+Pi) if np.isfinite(Pi) else f.max()
        fsq = q['c']/q['m'] if q['m'] > 0 else np.inf; Lam = p['W0']*fsq/(p['b1']*p['ft']**2)
        mask = np.abs(f-fs_) > 0.2*fs_; ho = np.nan
        if (f[mask] < fs_).sum() >= 3 and (f[mask] > fs_).sum() >= 3 and mask.sum() >= 8:
            ph = fit_hinge(f[mask], W[mask]); qh = fit_perf(f[mask], Pf[mask]); ho = regret(fall, fullE, model_opt(ph, qh, f.min(), f.max()))
        tau = 1/Pf; r2 = q['r2']
        rows.append(dict(bench=b, variant=variant, n=len(k), removed=[int(x) for x in rm.setting]+([] if variant == 'all' else [int(x) for x in df.setting[~df.setting.isin(d0.setting)]]),
                         ft=p['ft'], W0=p['W0'], b1=p['b1'], a2=p['a2'], rmse=p['rmse'], r2_perf=r2, memshare=q['m']/tau_model(q, fs_), Pi=Pi, Lam=Lam,
                         fstar=fs_, f_eq5=fe5, f_model=fm, reg_model=regret(fall, fullE, fm), reg_eq5=regret(fall, fullE, min(fe5, fall.max())),
                         reg_ft=regret(fall, fullE, p['ft']), reg_def=float(fullE[-1]/fullE.min()-1), reg_ho=ho))
        if variant == 'no_outliers': SW[b] = (k, p, q)
X = pd.DataFrame(rows); X.to_csv('./mi300x_sweeps.csv', index=False)
# hierarchical fit across the six workloads (cleaned, without outliers) and LOWO two-point / table
data = {b: (SW[b][0].setting.values.astype(float), SW[b][0].power.values) for b in SW}
ph_all = hfit('hinge', list(data.values()), *grids('hinge', list(data.values())))
hier = []
for b in SW:
    k, p, q = SW[b]; f, W, Pf = k.setting.values.astype(float), k.power.values, k.perf.values
    df_ = pd.DataFrame(dict(setting=sorted(P[b]), power=[D[b][c] for c in sorted(P[b])], perf=[P[b][c] for c in sorted(P[b])]))
    fall = df_.setting.values.astype(float); fullE = (df_.power/df_.perf).values
    others = [data[o] for o in data if o != b]
    po = hfit('hinge', others, np.arange(ph_all['ft']-80, ph_all['ft']+81, 10.), ph_all['s']*np.exp(np.linspace(-1, 1, 9)))
    i1 = np.argmin(np.abs(f-0.55*po['ft'])); i2 = np.argmin(np.abs(f-0.9*po['ft']))
    if i1 == i2: i2 = min(i2+1, len(f)-1)
    b1t = (W[i2]-W[i1])/(f[i2]-f[i1]); W0t = W[i1]-b1t*f[i1]
    t1, t2 = 1/Pf[i1], 1/Pf[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
    if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
    g = np.linspace(f.min(), f.max(), 8001)
    f2 = float(g[np.argmin(W_of('hinge', po, g, W0t, b1t)*tau_model(dict(c=c, m=m), g))])
    ftab = float(np.median([X[(X.bench == o) & (X.variant == 'no_outliers')].fstar.iloc[0] for o in SW if o != b]))
    hier.append(dict(bench=b, f_two_hier=f2, reg_two_hier=regret(fall, fullE, f2), f_table=ftab, reg_table=regret(fall, fullE, ftab)))
HI = pd.DataFrame(hier)
# caps (exact summary): best cap vs best clock and reachability with the 400 W minimum cap
caps = []
for b in SW:
    k, p, q = SW[b]; fs_ = X[(X.bench == b) & (X.variant == 'no_outliers')].fstar.iloc[0]
    Wst = float(D[b][int(fs_)]); caps.append(dict(bench=b, Wstar=Wst, reachable=Wst >= 400., ratio=float(fq.loc[b]['Opt_Eff_Efficiency']/cpm.loc[b]['Opt_Eff_Efficiency'])))
CA = pd.DataFrame(caps)
O['sweeps'] = X.round(5).to_dict('records'); O['hier'] = dict(ft=ph_all['ft'], kappa=ph_all['s'], a0=ph_all['a0'])
O['lowo'] = HI.round(5).to_dict('records'); O['caps'] = CA.round(4).to_dict('records')
nb = X[X.variant == 'no_outliers']; al = X[X.variant == 'all']
O['summary'] = dict(reg_model_mean=float(nb.reg_model.mean()), reg_eq5_mean=float(nb.reg_eq5.mean()), reg_ft_mean=float(nb.reg_ft.mean()), reg_def_mean=float(nb.reg_def.mean()),
                    reg_model_all_mean=float(al.reg_model.mean()), reg_ho_mean=float(nb.reg_ho.mean()) if nb.reg_ho.notna().any() else None,
                    reg_two_hier_mean=float(HI.reg_two_hier.mean()), reg_table_mean=float(HI.reg_table.mean()),
                    smooth=dict(bench=['eag1', 'stmv_pme_nvt'], reg_model=[float(nb[nb.bench == x].reg_model.iloc[0]) for x in ['eag1', 'stmv_pme_nvt']]))
json.dump(O, open('./numbers_mi300x.json', 'w'), indent=1, default=float)
print(X[['bench', 'variant', 'n', 'ft', 'W0', 'rmse', 'r2_perf', 'memshare', 'Pi', 'Lam', 'fstar', 'f_eq5', 'f_model', 'reg_model', 'reg_eq5', 'reg_ft', 'reg_def', 'reg_ho']].round(3).to_string())
print(HI.round(4).to_string()); print(CA.round(3).to_string()); print(json.dumps(O['summary'], indent=1), O['hier'])
