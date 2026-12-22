"""Revision analyses requested by the simulated reviews, built on core.py and results.csv.
Writes numbers_revision.json."""
import sys, json; sys.path.insert(0, '.')
from core import *
from scipy import stats

d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv')
rng = np.random.default_rng(7)
def boot(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; idx = rng.integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
def summ(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return dict(n=int(len(x)), mean=float(x.mean()), med=float(np.median(x)), p90=float(np.quantile(x, .9)), max=float(x.max()), ci=boot(x))

S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); f = k.setting.values.astype(float); W = k.power.values; P = k.perf.values
    fe, E = energy_curve(k)
    S[(code, gpu, bench)] = dict(f=f, W=W, P=P, E=E)
md = R[(R.code != 'FIRESTARTER') & R.reg_tab.notna()].copy().reset_index(drop=True)   # LOWO methods need other workloads on the GPU
O = {}

def closed_form(p, q, lo, hi):
    W0, b1, a2, ft, c, m = p['W0'], p['b1'], p['a2'], p['ft'], q['c'], q['m']
    if m <= 0:
        x = np.sqrt(ft**2 + W0/a2) if a2 > 0 else hi
    else:
        fs = c/m; Lam = W0*fs/(b1*ft**2)
        if Lam < 1: x = ft*np.sqrt(Lam)
        elif a2 <= 0: x = hi
        else:
            r = np.roots([2*a2, b1-2*a2*ft+a2*fs, 0., -(W0+a2*ft**2)*fs]); r = r[np.abs(r.imag) < 1e-9].real; x = r[r > 0].max()
    return float(np.clip(x, lo, hi))

# 0. closed form vs fine numerical minimisation, all 66 sweeps
dev = []
for _, r in R.iterrows():
    p = dict(W0=r.W0, b1=r.b1, a2=r.a2, ft=r.ft); q = dict(c=r.c, m=r.m); v = S[(r.code, r.gpu, r.bench)]
    lo, hi = v['f'].min(), v['f'].max()
    dev.append(abs(closed_form(p, q, lo, hi) - model_opt(p, q, lo, hi, grid=np.linspace(lo, hi, 200001))))
O['closed_vs_numeric_maxdev_MHz'] = float(max(dev))

# 1. LOWO table / two-point predictions (same recipe as step3), kept per sweep
ftab = []; f2 = []
for idx, row in md.iterrows():
    oth = md[(md.gpu == row.gpu) & (md.index != idx)]
    fto = oth.ft.median(); kap = (oth.a2/oth.b1).median()
    v = S[(row.code, row.gpu, row.bench)]; f, W, P = v['f'], v['W'], v['P']
    i1 = np.argmin(np.abs(f-0.55*fto)); i2 = np.argmin(np.abs(f-0.9*fto))
    if i1 == i2: i2 = min(i2+1, len(f)-1)
    b1 = (W[i2]-W[i1])/(f[i2]-f[i1]); W0 = W[i1]-b1*f[i1]
    t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
    if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
    f2.append(model_opt(dict(W0=W0, b1=b1, a2=kap*b1, ft=fto), dict(c=c, m=m), f.min(), f.max()))
    ftab.append(oth.fstar.median())
md['ftab'] = ftab; md['f2'] = f2

# 2. same 56 held-out sweeps: table vs held-out model
ho = md.dropna(subset=['reg_ho_model'])
O['ho56'] = dict(tab=summ(ho.reg_tab), two=summ(ho.reg_2pt), model=summ(ho.reg_ho_model),
                 paired_model_minus_tab=[float((ho.reg_ho_model-ho.reg_tab).mean()), *boot(ho.reg_ho_model-ho.reg_tab)])

# 3. non-leaky held-out: window centred on the LOWO table value
rows = []
for idx, row in md.iterrows():
    v = S[(row.code, row.gpu, row.bench)]; f, W, P, E = v['f'], v['W'], v['P'], v['E']; c0 = row.ftab
    mask = np.abs(f-c0) > 0.2*c0; nb = (f[mask] < c0).sum(); na = (f[mask] > c0).sum()
    if nb >= 3 and na >= 3 and mask.sum() >= 8:
        ph = fit_hinge(f[mask], W[mask]); qh = fit_perf(f[mask], P[mask]); fh = model_opt(ph, qh, f.min(), f.max())
        fh5 = np.sqrt(ph['ft']**2+ph['W0']/ph['a2']) if ph['a2'] > 0 else f.max()
        rows.append(dict(model=regret(f, E, fh), eq5=regret(f, E, fh5), err=abs(fh-row.fstar), tab=row.reg_tab))
H = pd.DataFrame(rows)
O['ho_tablecentred'] = dict(model=summ(H.model), eq5=summ(H.eq5), err=float(H.err.mean()), tab=summ(H.tab),
                            paired_model_minus_tab=[float((H.model-H.tab).mean()), *boot(H.model-H.tab)])

# 4. table with two-point fallback
for thr in (100, 150, 200):
    use = np.abs(md.f2-md.ftab) > thr
    comb = np.where(use, md.reg_2pt, md.reg_tab); err = np.where(use, md.err_2pt, md.err_tab)
    O[f'combined_{thr}'] = dict(**summ(comb), err=float(err.mean()), n_two=int(use.sum()),
                               which=md[use][['gpu', 'bench']].values.tolist(),
                               paired_minus_tab=[float((comb-md.reg_tab).mean()), *boot(comb-md.reg_tab)])

# 5. noise floor
fl = []
rng2 = np.random.default_rng(1)
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f = v['f']
    p = dict(W0=r.W0, b1=r.b1, a2=r.a2, ft=r.ft); q = dict(c=r.c, m=r.m); Et = W_hinge(p, f)*tau_model(q, f)
    j = np.argmin(Et); x = []
    for _ in range(400):
        En = Et*(1+0.01*rng2.standard_normal(len(Et))); x.append(En[j]/En.min()-1)
    fl.append(np.mean(x))
O['noise_floor'] = dict(mean=float(np.mean(fl)), med=float(np.median(fl)))

# 6. f_t profile-likelihood intervals and +-1 step sensitivity
W_, sens = [], []
for _, r in R.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W, P, E = v['f'], v['W'], v['P'], v['E']
    fs_ = np.sort(f); grid = np.arange(np.ceil(fs_[3]/5)*5, fs_[-3]+1e-9, 5.)
    sse = np.array([fit_lin_nonneg(hinge_basis(f, g), W)[1] for g in grid]); n = len(f)
    ok = grid[sse <= sse.min()*(1+stats.f.ppf(.95, 1, n-4)/(n-4))]
    step = float(np.median(np.diff(fs_)))
    W_.append(dict(gpu=r.gpu, md=r.code != 'FIRESTARTER', w=float(ok.max()-ok.min())))
    q = fit_perf(f, P); o = []
    for g in (r.ft-step, r.ft+step):
        beta, _ = fit_lin_nonneg(hinge_basis(f, g), W); p = dict(W0=beta[0], b1=beta[1], a2=beta[2], ft=g)
        o.append(regret(f, E, model_opt(p, q, f.min(), f.max())))
    sens.append(dict(md=r.code != 'FIRESTARTER', base=r.reg_model, lo=o[0], hi=o[1]))
Wd = pd.DataFrame(W_); Sd = pd.DataFrame(sens); Sm = Sd[Sd.md]
O['ft_ci_width_md_by_gpu'] = Wd[Wd.md].groupby('gpu').w.median().to_dict()
O['ft_shift'] = dict(base=float(Sm.base.mean()), minus=float(Sm.lo.mean()), plus=float(Sm.hi.mean()))

# 7. ED^2P: local root vs global minimum on [fmin,fmax]; ED^2P trade-off
mism = 0
for _, r in R.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; lo, hi = v['f'].min(), v['f'].max()
    p = dict(W0=r.W0, b1=r.b1, a2=r.a2, ft=r.ft); q = dict(c=r.c, m=0.)
    g = np.linspace(lo, hi, 20001); J = W_hinge(p, g)*tau_model(q, g)**3; gmin = g[np.argmin(J)]
    A, B, C = -r.a2, 2*(2*r.a2*r.ft-r.b1), -3*(r.W0+r.a2*r.ft**2)
    rt = np.roots([A, B, C]); rt = rt[np.isreal(rt)].real; good = [x for x in rt if x > r.ft and 2*A*x+B > 0]
    loc = min(good) if good else np.inf
    if (lo <= loc <= hi and abs(gmin-loc) > 1) or (not good and abs(gmin-hi) > 1): mism += 1
O['ed2p_local_ne_global'] = mism
sv, ls, am = [], [], 0
for _, r in R.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; W, P, E = v['W'], v['P'], v['E']
    j = np.argmin(W/P**3); sv.append(1-E[j]/E[-1]); ls.append(1-P[j]/P[-1]); am += int(j == len(W)-1)
O['ed2p_tradeoff'] = dict(save_med=float(np.median(sv)), loss_med=float(np.median(ls)), at_max=am)

# 8. static share of power at f_t (MD)
O['static_share_ft_med'] = float((md.W0/(md.W0+md.b1*md.ft)).median())

json.dump(O, open('./numbers_revision.json', 'w'), indent=1, default=float)
def pr(k, x): print(f"{k:22s} n={x['n']} mean {100*x['mean']:.2f} [{100*x['ci'][0]:.2f},{100*x['ci'][1]:.2f}] med {100*x['med']:.2f} p90 {100*x['p90']:.1f} max {100*x['max']:.1f}")
print('closed vs numeric max dev MHz', O['closed_vs_numeric_maxdev_MHz'])
for k in ['tab', 'two', 'model']: pr('ho56 '+k, O['ho56'][k])
print('ho56 paired model-tab', np.round(100*np.array(O['ho56']['paired_model_minus_tab']), 2))
for k in ['model', 'eq5', 'tab']: pr('tablecentred '+k, O['ho_tablecentred'][k])
print('tablecentred err', round(O['ho_tablecentred']['err'], 1), 'paired', np.round(100*np.array(O['ho_tablecentred']['paired_model_minus_tab']), 2))
for t in (100, 150, 200):
    x = O[f'combined_{t}']; pr(f'combined {t}', x); print('   n_two', x['n_two'], x['which'], 'err', round(x['err']), 'paired', np.round(100*np.array(x['paired_minus_tab']), 2))
print('noise floor', O['noise_floor']); print('ft CI', O['ft_ci_width_md_by_gpu'], 'shift', O['ft_shift'])
print('ed2p mism', mism, 'tradeoff', O['ed2p_tradeoff'], 'static share', O['static_share_ft_med'])
