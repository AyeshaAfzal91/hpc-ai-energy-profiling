"""Model-rigor checks for the revision: missing physics (node power), approximation errors
(compute-bound theorems vs. full model, quadratic flatness), the f_B = 0 assumption,
uncertainty of the predicted optimum, residual structure. Writes numbers_model.json."""
import sys, json; sys.path.insert(0, '.')
from core import *

d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv')
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); S[(code, gpu, bench)] = dict(f=k.setting.values.astype(float), W=k.power.values, P=k.perf.values)
md = R[R.code != 'FIRESTARTER'].reset_index(drop=True)
O = {}; rng = np.random.default_rng(11)
def P_(r): return dict(W0=r.W0, b1=r.b1, a2=r.a2, ft=r.ft)
def Q_(r): return dict(c=r.c, m=r.m)

# 1. missing physics: host/node power attributed per GPU (constant Delta added to W0)
node = {}
for D in (25, 50, 100):
    shift, reg_board = [], []
    for _, r in md.iterrows():
        v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']
        p = P_(r); p2 = dict(p, W0=p['W0']+D)
        f0 = model_opt(p, Q_(r), f.min(), f.max()); f1 = model_opt(p2, Q_(r), f.min(), f.max())
        shift.append((f1-f0)/f0)
        En = (W+D)/P                       # node-level energy per unit work, measured
        reg_board.append(np.interp(r.fstar, f, En)/En.min()-1)   # cost of using the board optimum
    node[D] = dict(shift_med=float(np.median(shift)), shift_max=float(np.max(shift)),
                   regret_board_opt_mean=float(np.mean(reg_board)), regret_board_opt_max=float(np.max(reg_board)))
O['node_power'] = node

# 2. compute-bound approximations vs full model (MD has frequency-insensitive time)
el_cb, el_full, C_cb, C_full = [], [], [], []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; lo, hi = 0.3*r.ft, 3*r.ft
    p, q = P_(r), Q_(r); g = np.linspace(lo, hi, 400001)
    f0 = model_opt(p, q, lo, hi, grid=g); f1 = model_opt(dict(p, W0=p['W0']*1.01), q, lo, hi, grid=g)
    el_full.append(np.log(f1/f0)/np.log(1.01)); Pi = r.Pi; el_cb.append(0.5*Pi/(1+Pi))
    # curvature of energy at the optimum: C = 0.5 f^2 E''/E
    h = 0.002*f0; E = lambda x: W_hinge(p, x)*tau_model(q, x)
    C_full.append(0.5*f0**2*(E(f0+h)-2*E(f0)+E(f0-h))/h**2/E(f0)); C_cb.append(r.C)
el_cb, el_full = np.array(el_cb), np.array(el_full)
O['elasticity'] = dict(cb_med=float(np.median(el_cb)), full_med=float(np.median(el_full)),
                       absdiff_med=float(np.median(np.abs(el_full-el_cb))), absdiff_max=float(np.max(np.abs(el_full-el_cb))),
                       full_range=[float(el_full.min()), float(el_full.max())])
O['flatness_C'] = dict(cb_med=float(np.median(C_cb)), full_med=float(np.median(C_full)),
                       full_iqr=[float(np.quantile(C_full, .25)), float(np.quantile(C_full, .75))])

# 3. 10 % worse-side cost: measured vs full model (exact) vs quadratic law
meas, exact, quad = [], [], []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']; E = W/P
    fs_ = r.fstar
    if 0.9*fs_ < f.min() or 1.1*fs_ > f.max(): continue
    meas.append(max(np.interp(0.9*fs_, f, E), np.interp(1.1*fs_, f, E))/E.min()-1)
    p, q = P_(r), Q_(r); fm = model_opt(p, q, f.min(), f.max(), grid=np.linspace(f.min(), f.max(), 40001))
    Em = lambda x: W_hinge(p, x)*tau_model(q, x)
    exact.append(max(Em(0.9*fm), Em(1.1*fm))/Em(fm)-1); quad.append(r.C*0.01)
O['ten_percent'] = dict(n=len(meas), measured_med=float(np.median(meas)), exact_model_med=float(np.median(exact)),
                        quadratic_med=float(np.median(quad)))

# 4. assumption f_B = 0 in the MD fits: fit tau = c/f + m*max(1, fB/f) and compare by AICc
def aicc(sse, n, k): return n*np.log(sse/n)+2*k+2*k*(k+1)/(n-k-1)
better = 0; fBs = []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, P = v['f'], v['P']; tau = 1/P; n = len(f)
    q0 = fit_perf(f, P); sse0 = float(((tau-tau_model(q0, f))**2).sum())
    best = (np.inf, 0)
    for fB in np.unique(f)[1:-2]:
        X = np.column_stack([1/f, np.maximum(1, fB/f)]); beta, *_ = np.linalg.lstsq(X, tau, rcond=None)
        if beta[1] < 0: continue
        sse = float(((tau-X@beta)**2).sum()); best = min(best, (sse, fB))
    if best[0] < np.inf and aicc(best[0], n, 4) + 2 < aicc(sse0, n, 3):   # k incl. noise variance
        better += 1; fBs.append(best[1])
O['fB_test'] = dict(n_md=len(md), n_fB_preferred=better, fB_values=[float(x) for x in fBs])

# 5. uncertainty of the predicted optimum: residual bootstrap of both fits (200 reps)
widths = []; steps = []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']
    p = fit_hinge(f, W); q = fit_perf(f, P); rw = W-W_hinge(p, f); tau = 1/P; rt = tau-tau_model(q, f)
    fo = []
    for _ in range(200):
        Wb = W_hinge(p, f)+rng.choice(rw, len(f)); tb = tau_model(q, f)+rng.choice(rt, len(f))
        pb = fit_hinge(f, Wb); qb = fit_perf(f, 1/tb); fo.append(model_opt(pb, qb, f.min(), f.max()))
    lo_, hi_ = np.quantile(fo, [.025, .975]); widths.append(hi_-lo_); steps.append(np.median(np.diff(np.sort(f))))
widths = np.array(widths); steps = np.array(steps)
O['fstar_ci'] = dict(width_med=float(np.median(widths)), width_p90=float(np.quantile(widths, .9)),
                     ratio_to_step_med=float(np.median(widths/steps)), by_gpu=pd.Series(widths, index=md.gpu).groupby(level=0).median().to_dict())

# 6. residual structure of the power fit: lag-1 autocorrelation of residuals ordered by clock
ac = []
for _, r in R.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W = v['f'], v['W']; res = W-W_hinge(P_(r), f)
    if res.std() > 0: ac.append(np.corrcoef(res[:-1], res[1:])[0, 1])
ac = np.array(ac); n = R.npts.median()
O['resid_ac1'] = dict(med=float(np.median(ac)), frac_sig=float(np.mean(ac > 2/np.sqrt(n))))

# 7. regime/existence conditions evaluated on fitted parameters
O['conditions'] = dict(Lam_min=float(md.Lam.min()), edp_exist_min=float(R.edp_exist.min()),
                       a2_zero=int((R.a2 <= 0).sum()))

# 8. 10 % cost under the measurement protocol: fitted model as truth, sweep grid, linear interpolation, 1 % noise
rng3 = np.random.default_rng(3); sim, nf = [], []
for _, r in md.iterrows():
    f = S[(r.code, r.gpu, r.bench)]['f']; Et = W_hinge(P_(r), f)*tau_model(Q_(r), f)
    def c10(E):
        x = f[np.argmin(E)]
        if 0.9*x < f.min() or 1.1*x > f.max(): return np.nan
        return max(np.interp(0.9*x, f, E), np.interp(1.1*x, f, E))/E.min()-1
    nf.append(c10(Et)); sim.append(np.nanmean([c10(Et*(1+0.01*rng3.standard_normal(len(f)))) for _ in range(300)]))
O['ten_percent']['sim_grid_only_med'] = float(np.nanmedian(nf)); O['ten_percent']['sim_noise_grid_med'] = float(np.nanmedian(sim))

# 9. neglected cubic term of the voltage expansion: hinge + a3 (f-ft)^3
pref = 0; dfs = []; dreg = []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']; E = W/P; n = len(f)
    fs_ = np.sort(f); best = None
    for ft in np.arange(np.ceil(fs_[3]/5)*5, fs_[-3]+1e-9, 5.):
        x = np.clip(f-ft, 0, None); X = np.column_stack([np.ones_like(f), f, x**2, x**3])
        b, *_ = np.linalg.lstsq(X, W, rcond=None); sse = float(((W-X@b)**2).sum())
        if best is None or sse < best[0]: best = (sse, ft, b)
    sse, ft, b = best; h = fit_hinge(f, W); q = fit_perf(f, P)
    if aicc(sse, n, 6)+2 < aicc(h['sse'], n, 5): pref += 1
    g = np.linspace(f.min(), f.max(), 20001); x = np.clip(g-ft, 0, None)
    fc = g[np.argmin((b[0]+b[1]*g+b[2]*x**2+b[3]*x**3)*tau_model(q, g))]; fh = model_opt(h, q, f.min(), f.max(), grid=g)
    dfs.append(abs(fc-fh)); dreg.append(regret(f, E, fc)-regret(f, E, fh))
O['cubic_term'] = dict(pref=pref, df_med=float(np.median(dfs)), df_max=float(np.max(dfs)), dreg_mean=float(np.mean(dreg)))

json.dump(O, open('./numbers_model.json', 'w'), indent=1, default=float)
print(json.dumps(O, indent=1, default=float))
