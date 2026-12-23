"""Refinements without new measurements: (1) partial pooling, (2) W0 vs memory activity, (3) compute/memory
overlap in the time model, (4) uncertainty-robust clock choice, (5) energy-targeted fitting, (6) power limit and
delivered-clock ceiling inside the model. Each is evaluated held-out against the current methods.
Writes numbers_refine.json."""
import sys, json; sys.path.insert(0, '.')
from core import *
from hier import fit as hfit, grids, W_of, basis
from scipy import stats
from scipy.optimize import least_squares

d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv')
S, RAW = {}, {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); S[(code, gpu, bench)] = dict(f=k.setting.values.astype(float), W=k.power.values, P=k.perf.values)
    s2 = s.sort_values('setting'); RAW[(code, gpu, bench)] = dict(f=s2.setting.values.astype(float), W=s2.power.values, P=s2.perf.values)
md = R[R.code != 'FIRESTARTER'].reset_index(drop=True)
G = ['A40', 'A100', 'H100', 'H200', 'MI300X']; O = {}; rng = np.random.default_rng(9)   # hierarchical fits need several workloads per GPU (not B300)
def keys_of(g): return [(r.code, r.gpu, r.bench) for _, r in md[md.gpu == g].iterrows()]
def boot(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
def window(f, E):
    fs_ = f[np.argmin(E)]; mask = np.abs(f-fs_) > 0.2*fs_
    ok = (f[mask] < fs_).sum() >= 3 and (f[mask] > fs_).sum() >= 3 and mask.sum() >= 8
    return mask, ok
def opt_grid(Wf, tf, f):
    g = np.linspace(f.min(), f.max(), 8001); return float(g[np.argmin(Wf(g)*tf(g))])

# ---------------------------------------------------------------- (1) partial pooling (empirical Bayes)
def ft_profile(f, W):
    fs_ = np.sort(f); grid = np.arange(np.ceil(fs_[3]/5)*5, fs_[-3]+1e-9, 5.)
    sse = np.array([fit_lin_nonneg(hinge_basis(f, g), W)[1] for g in grid]); n = len(f)
    best = grid[np.argmin(sse)]; thr = sse.min()*(1+stats.f.ppf(.6827, 1, n-4)/(n-4))   # 1-sigma interval
    ok = grid[sse <= thr]; se = max((ok.max()-ok.min())/2, 2.5)
    return float(best), float(se)
def fit_at_ft(f, W, ft):
    beta, sse = fit_lin_nonneg(hinge_basis(f, ft), W); return dict(W0=beta[0], b1=beta[1], a2=beta[2], ft=ft, sse=sse)
def pooled_params(f, W, prior):
    """prior: dict(ft, tau_ft, a0, kappa, tau_r) from other workloads. Shrinks f_t and the curvature residual."""
    ft_hat, se = ft_profile(f, W)
    w = prior['tau_ft']**2/(prior['tau_ft']**2+se**2); ft = w*ft_hat+(1-w)*prior['ft']
    p = fit_at_ft(f, W, ft)
    # curvature: a2 = a0 + kappa*b1 + r ; shrink r (relative) toward 0 with its sampling sd from a quick residual bootstrap
    X = hinge_basis(f, ft); res = W-X@np.array([p['W0'], p['b1'], p['a2']]); a2s = []
    for _ in range(60):
        Wb = X@np.array([p['W0'], p['b1'], p['a2']])+rng.choice(res, len(f)); a2s.append(fit_lin_nonneg(X, Wb)[0][2])
    se_a2 = float(np.std(a2s))+1e-12; a2_prior = prior['a0']+prior['kappa']*p['b1']
    tau_a = prior['tau_r']*a2_prior; wa = tau_a**2/(tau_a**2+se_a2**2)
    a2 = wa*p['a2']+(1-wa)*a2_prior
    # refit W0, b1 with f_t and a2 fixed
    x = np.clip(f-ft, 0, None); Xl = np.column_stack([np.ones_like(f), f]); bl, *_ = np.linalg.lstsq(Xl, W-a2*x**2, rcond=None)
    return dict(W0=bl[0], b1=bl[1], a2=a2, ft=ft, w_ft=w, w_a2=wa)
def prior_from(keys, exclude=None):
    rows = md[md.apply(lambda r: (r.code, r.gpu, r.bench) in keys and (r.code, r.gpu, r.bench) != exclude, axis=1)]
    ft_m = rows.ft.median(); var_ft = max(rows.ft.var() - np.mean([ft_profile(S[(r.code, r.gpu, r.bench)]['f'], S[(r.code, r.gpu, r.bench)]['W'])[1]**2 for _, r in rows.iterrows()]), 15.**2)
    lr = stats.linregress(rows.b1, rows.a2); resid = (rows.a2-(lr.intercept+lr.slope*rows.b1))/(lr.intercept+lr.slope*rows.b1)
    return dict(ft=ft_m, tau_ft=np.sqrt(var_ft), a0=max(lr.intercept, 0), kappa=lr.slope, tau_r=float(resid.std()))
pp_in, pp_ho, pp_tp, wft, wa2, ac_pp = [], [], [], [], [], []
for g in G:
    K = keys_of(g)
    for k in K:
        v = S[k]; f, W, P = v['f'], v['W'], v['P']; E = W/P; pr = prior_from(K, exclude=k)
        p = pooled_params(f, W, pr); q = fit_perf(f, P)
        fo = opt_grid(lambda x: W_hinge(p, x), lambda x: tau_model(q, x), f); pp_in.append(regret(f, E, fo)); wft.append(p['w_ft']); wa2.append(p['w_a2'])
        res = W-W_hinge(p, f); ac_pp.append(np.corrcoef(res[:-1], res[1:])[0, 1])
        mask, ok = window(f, E)
        if ok:
            ph = pooled_params(f[mask], W[mask], pr); qh = fit_perf(f[mask], P[mask])
            pp_ho.append(dict(key=k, reg=regret(f, E, opt_grid(lambda x: W_hinge(ph, x), lambda x: tau_model(qh, x), f))))
md_ = md.set_index(['code', 'gpu', 'bench'])
HOpp = pd.DataFrame(pp_ho); HOpp['per'] = [md_.loc[k].reg_ho_model for k in HOpp.key]
hier_ho = pd.read_csv('./ext_heldout.csv'); hh = hier_ho[hier_ho.kind == 'hinge'].set_index(['code', 'gpu', 'bench']).reg
HOpp['hier'] = [hh.loc[k] for k in HOpp.key]
O['pool'] = dict(insample=boot(pp_in), heldout=boot(HOpp.reg), minus_persweep=boot(HOpp.reg-HOpp.per), minus_hier=boot(HOpp.reg-HOpp.hier),
                 w_ft_med=float(np.median(wft)), w_a2_med=float(np.median(wa2)), resid_ac1_med=float(np.nanmedian(ac_pp)),
                 rmse_ratio_to_persweep=None)

# ---------------------------------------------------------------- (2) W0 vs memory activity
w0 = {}
for g in G:
    s = md[md.gpu == g]
    x = s.m/(s.c/s.fstar+s.m)             # frequency-insensitive share at the optimum
    lr = stats.linregress(x, s.W0); lr2 = stats.linregress(s.b1, s.W0)
    w0[g] = dict(r_mem=float(lr.rvalue), p_mem=float(lr.pvalue), slope_W_per_share=float(lr.slope), r_b1=float(lr2.rvalue), p_b1=float(lr2.pvalue),
                 W0_cv=float(s.W0.std()/s.W0.mean()))
pooled = md.assign(ms=md.m/(md.c/md.fstar+md.m), W0c=md.W0-md.groupby('gpu').W0.transform('mean'), msc=lambda z: z.ms-z.groupby('gpu').ms.transform('mean'))
lrp = stats.linregress(pooled.msc, pooled.W0c)
O['W0_memory'] = dict(by_gpu=w0, pooled_within_gpu=dict(r=float(lrp.rvalue), p=float(lrp.pvalue), slope=float(lrp.slope),
                      var_explained=float(lrp.rvalue**2)))

# ---------------------------------------------------------------- (3) overlap: tau = ((c/f)^p + m^p)^(1/p)
def fit_overlap(f, P, p):
    tau = 1/P
    def r(z): c, m = np.exp(z); return ((c/f)**p+m**p)**(1/p)/tau-1
    q0 = fit_perf(f, P); z0 = np.log([max(q0['c'], 1e-9), max(q0['m'], 1e-6*q0['c']/f.max())])
    o = least_squares(r, z0); c, m = np.exp(o.x); return dict(c=c, m=m, p=p, sse=float(((((c/f)**p+m**p)**(1/p)/tau-1)**2).sum()))   # relative residuals, as fitted
def tau_ov(q, f): return ((q['c']/f)**q['p']+q['m']**q['p'])**(1/q['p'])
ps = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
ov = {}
for g in G:
    K = keys_of(g); tot = {}
    for p in ps:
        tot[p] = sum(fit_overlap(S[k]['f'], S[k]['P'], p)['sse'] for k in K)
    n = sum(len(S[k]['f']) for k in K); kpar = 2*len(K)
    aic = {p: n*np.log(tot[p]/n)+2*(kpar+(0 if p == 1 else 1)) for p in ps}
    ov[g] = dict(best_p=min(aic, key=aic.get), daic_best_vs_additive=float(aic[min(aic, key=aic.get)]-aic[1.0]))
O['overlap'] = ov
# held-out with the GPU's best p (chosen from the other workloads would be stricter; p is a per-GPU constant)
ho3, ms_shift, lam_shift = [], [], []
for g in G:
    pbest = ov[g]['best_p']
    for k in keys_of(g):
        v = S[k]; f, W, P = v['f'], v['W'], v['P']; E = W/P; mask, ok = window(f, E)
        qf = fit_overlap(f, P, pbest); q1 = fit_perf(f, P); fsq = f[np.argmin(E)]
        ms_shift.append(qf['m']/tau_ov(qf, fsq)-q1['m']/tau_model(q1, fsq))
        if ok:
            ph = fit_hinge(f[mask], W[mask]); qh = fit_overlap(f[mask], P[mask], pbest)
            fo = opt_grid(lambda x: W_hinge(ph, x), lambda x: tau_ov(qh, x), f)
            ho3.append(dict(key=k, reg=regret(f, E, fo), per=md_.loc[k].reg_ho_model))
H3 = pd.DataFrame(ho3)
O['overlap_eval'] = dict(heldout=boot(H3.reg), minus_persweep=boot(H3.reg-H3.per), memshare_shift_med=float(np.median(ms_shift)))

# ---------------------------------------------------------------- (4) robust clock: minimise expected energy over bootstrap replicates
rb = []
for _, r in md.iterrows():
    k = (r.code, r.gpu, r.bench); v = S[k]; f, W, P = v['f'], v['W'], v['P']; E = W/P; mask, ok = window(f, E)
    if not ok: continue
    fm, Wm, Pm = f[mask], W[mask], P[mask]; p = fit_hinge(fm, Wm); q = fit_perf(fm, Pm)
    rw = Wm-W_hinge(p, fm); rt = 1/Pm-tau_model(q, fm); g = np.linspace(f.min(), f.max(), 2001); acc = np.zeros_like(g); fpts = []
    for _ in range(120):
        pb = fit_hinge(fm, W_hinge(p, fm)+rng.choice(rw, len(fm))); qb = fit_perf(fm, 1/(tau_model(q, fm)+rng.choice(rt, len(fm))))
        Eb = W_hinge(pb, g)*tau_model(qb, g); acc += Eb/Eb.min(); fpts.append(g[np.argmin(Eb)])
    f_rob = g[np.argmin(acc)]; f_pt = model_opt(p, q, f.min(), f.max())
    rb.append(dict(reg_rob=regret(f, E, f_rob), reg_pt=regret(f, E, f_pt), shift=f_rob-f_pt))
RB = pd.DataFrame(rb)
O['robust'] = dict(point=boot(RB.reg_pt), robust=boot(RB.reg_rob), diff=boot(RB.reg_rob-RB.reg_pt), shift_med=float(RB['shift'].median()),
                   max_point=float(RB.reg_pt.max()), max_robust=float(RB.reg_rob.max()))

# ---------------------------------------------------------------- (5) energy-targeted joint fit of (W0,b1,a2,ft,c,m)
def fit_energy(f, W, P, lam=3.0):
    p0 = fit_hinge(f, W); q0 = fit_perf(f, P); tau = 1/P; E = W*tau
    sW, sT = np.std(W-W_hinge(p0, f))+1e-9, np.std(tau-tau_model(q0, f))+1e-12
    def r(z):
        W0, b1, a2, ft, c, m = z; p = dict(W0=W0, b1=b1, a2=abs(a2), ft=ft); q = dict(c=c, m=abs(m))
        Wh, Th = W_hinge(p, f), tau_model(q, f); Eh = Wh*Th
        return np.r_[(W-Wh)/sW, (tau-Th)/sT, lam*(E-Eh)/E/0.01]
    z0 = [p0['W0'], p0['b1'], p0['a2'], p0['ft'], q0['c'], q0['m']]
    o = least_squares(r, z0, x_scale='jac'); W0, b1, a2, ft, c, m = o.x
    return dict(W0=W0, b1=b1, a2=abs(a2), ft=ft), dict(c=c, m=abs(m))
e5 = []
for _, r in md.iterrows():
    k = (r.code, r.gpu, r.bench); v = S[k]; f, W, P = v['f'], v['W'], v['P']; E = W/P; mask, ok = window(f, E)
    if not ok: continue
    p, q = fit_energy(f[mask], W[mask], P[mask]); fo = model_opt(p, q, f.min(), f.max())
    e5.append(dict(reg=regret(f, E, fo), per=r.reg_ho_model))
E5 = pd.DataFrame(e5)
O['energy_fit'] = dict(heldout=boot(E5.reg), minus_persweep=boot(E5.reg-E5.per))

# ---------------------------------------------------------------- (6) limit and delivered-clock ceiling inside the model (no filtering)
WL = {'A40': 300., 'A100': 400., 'H100': 500., 'H200': 600., 'B300': 1100., 'MI300X': 750.}
six = []
for _, r in R.iterrows():
    k = (r.code, r.gpu, r.bench); v = RAW[k]; f, W, P = v['f'], v['W'], v['P']; tau = 1/P; best = None
    cands = np.unique(f)[-8:] if r.gpu in ('H100', 'H200') else [np.inf]
    for fc in list(cands)+[np.inf]:
        fe = np.minimum(f, fc)
        fs_ = np.sort(np.unique(fe)); grid = np.arange(np.ceil(fs_[3]/5)*5, fs_[-3]+1e-9, 5.)
        for ft in grid[::2]:
            X = hinge_basis(fe, ft); beta, _ = fit_lin_nonneg(X, W)
            Wh = np.minimum(X@beta, WL[r.gpu]); sse_w = float(((W-Wh)**2).sum())
            q = fit_perf(fe, P); sse_t = float(((tau-tau_model(q, fe))**2/np.var(tau)).sum())
            score = sse_w/np.var(W)+sse_t
            if best is None or score < best[0]: best = (score, fc, ft, beta, q)
    _, fc, ft, beta, q = best; p = dict(W0=beta[0], b1=beta[1], a2=beta[2], ft=ft)
    E = W/P; hi = min(f.max(), fc); g = np.linspace(f.min(), hi, 8001)
    fo = float(g[np.argmin(np.minimum(W_hinge(p, g), WL[r.gpu])*tau_model(q, g))])
    six.append(dict(gpu=r.gpu, md=r.code != 'FIRESTARTER', fc=fc, ft=ft, ft_filtered=r.ft, reg=regret(f, E, fo), reg_filtered=r.reg_model))
SX = pd.DataFrame(six); sm = SX[SX.md]
O['limit_ceiling'] = dict(reg_mean=float(SX.reg.mean()), reg_filtered_mean=float(SX.reg_filtered.mean()),
                          ft_med_by_gpu=sm.groupby('gpu').ft.median().to_dict(), ft_filtered_med_by_gpu=sm.groupby('gpu').ft_filtered.median().to_dict(),
                          fc_med_hopper=float(SX[np.isfinite(SX.fc)].fc.median()) if np.isfinite(SX.fc).any() else None,
                          n_ceiling=int(np.isfinite(SX.fc).sum()))

json.dump(O, open('./numbers_refine.json', 'w'), indent=1, default=float)
print(json.dumps(O, indent=1, default=float))
