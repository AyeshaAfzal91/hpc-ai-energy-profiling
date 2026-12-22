"""Model extensions for the revision: (1) hierarchical per-GPU fits, (2) physical voltage form,
(3) uncertainty of optima and derived parameters, (4) node-level optimum, (10) throughput-constrained optimum.
Writes numbers_ext.json and ext_sweeps.csv."""
import sys, json; sys.path.insert(0, '.')
from core import *
from hier import *

d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv')
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); S[(code, gpu, bench)] = dict(f=k.setting.values.astype(float), W=k.power.values, P=k.perf.values)
md = R[R.code != 'FIRESTARTER'].reset_index(drop=True)
G = ['A40', 'A100', 'H100', 'H200', 'MI300X']   # hierarchical fits need several workloads per GPU (not B300)
O = {}; rng = np.random.default_rng(5)
def keys_of(g): return [(r.code, r.gpu, r.bench) for _, r in md[md.gpu == g].iterrows()]

def opt_from(kind, p, W0, b1, q, f):
    g = np.linspace(f.min(), f.max(), 8001)
    return float(g[np.argmin(W_of(kind, p, g, W0, b1)*tau_model(q, g))])

# ---------------- (1)+(2): full hierarchical fits, AICc vs per-sweep hinge
FITS = {}; rows = []
for kind in ('hinge', 'phys'):
    for g in G:
        K = keys_of(g); data = [(S[k]['f'], S[k]['W']) for k in K]
        p = fit(kind, data, *grids(kind, data)); FITS[(kind, g)] = (p, K)
O['hier'] = {}
for g in G:
    K = keys_of(g); n = sum(len(S[k]['f']) for k in K)
    sse_ps = float(md[md.gpu == g].sse.sum()); k_ps = 4*len(K)
    e = dict(n_pts=n, n_wl=len(K), persweep=dict(sse=sse_ps, k=k_ps, aicc=aicc(sse_ps, n, k_ps), rmse=np.sqrt(sse_ps/n)))
    for kind in ('hinge', 'phys'):
        p, _ = FITS[(kind, g)]
        e[kind] = dict(ft=p['ft'], s=p['s'], a0=p['a0'], sse=p['sse'], k=p['k'], aicc=aicc(p['sse'], n, p['k']), rmse=np.sqrt(p['sse']/n))
    O['hier'][g] = e

# in-sample optimum of each workload under each hierarchical model
for kind in ('hinge', 'phys'):
    for g in G:
        p, K = FITS[(kind, g)]
        for i, k in enumerate(K):
            v = S[k]; q = fit_perf(v['f'], v['P']); E = v['W']/v['P']
            fo = opt_from(kind, p, p['W0'][i], p['b1'][i], q, v['f'])
            rows.append(dict(kind=kind, code=k[0], gpu=g, bench=k[2], f_in=fo, reg_in=regret(v['f'], E, fo)))
X = pd.DataFrame(rows)

# residual autocorrelation (lag 1) per workload: per-sweep hinge vs hierarchical phys
ac = {'persweep': [], 'phys': [], 'hinge': []}
for g in G:
    for kind in ('hinge', 'phys'):
        p, K = FITS[(kind, g)]
        for i, k in enumerate(K):
            v = S[k]; res = v['W']-W_of(kind, p, v['f'], p['W0'][i], p['b1'][i]); ac[kind].append(np.corrcoef(res[:-1], res[1:])[0, 1])
    for k in keys_of(g):
        v = S[k]; ph = fit_hinge(v['f'], v['W']); res = v['W']-W_hinge(ph, v['f']); ac['persweep'].append(np.corrcoef(res[:-1], res[1:])[0, 1])
O['resid_ac1_median'] = {k: float(np.nanmedian(v)) for k, v in ac.items()}

# ---------------- held-out (window around the measured optimum, as in Table II) and LOWO two-point
ho, tp = [], []
for kind in ('hinge', 'phys'):
    for g in G:
        Kall = keys_of(g); p_full, _ = FITS[(kind, g)]
        for k in Kall:
            v = S[k]; f, W, P = v['f'], v['W'], v['P']; E = W/P; fs_ = f[np.argmin(E)]
            others = [(S[o]['f'], S[o]['W']) for o in Kall if o != k]
            # held-out: target keeps only points outside +-20 % of its optimum
            mask = np.abs(f-fs_) > 0.2*fs_
            if (f[mask] < fs_).sum() >= 3 and (f[mask] > fs_).sum() >= 3 and mask.sum() >= 8:
                ftg = np.arange(p_full['ft']-60, p_full['ft']+61, 15.); sg = p_full['s']*np.exp(np.linspace(-0.7, 0.7, 7))
                ph = fit(kind, others+[(f[mask], W[mask])], ftg, sg)
                q = fit_perf(f[mask], P[mask]); fo = opt_from(kind, ph, ph['W0'][-1], ph['b1'][-1], q, f)
                ho.append(dict(kind=kind, gpu=g, code=k[0], bench=k[2], reg=regret(f, E, fo), err=abs(fo-fs_)))
            # LOWO two-point: shared parameters from the other workloads, (W0,b1,c,m) from two runs of the target
            ftg = np.arange(p_full['ft']-60, p_full['ft']+61, 15.); sg = p_full['s']*np.exp(np.linspace(-0.7, 0.7, 7))
            po = fit(kind, others, ftg, sg)
            i1 = np.argmin(np.abs(f-0.55*po['ft'])); i2 = np.argmin(np.abs(f-0.9*po['ft']))
            if i1 == i2: i2 = min(i2+1, len(f)-1)
            gb, _ = basis(kind, f[[i1, i2]], po['ft'], po['s'])
            A = np.array([[1, gb[0]], [1, gb[1]]]); W0t, b1t = np.linalg.solve(A, W[[i1, i2]]-po['a0']*np.clip(f[[i1, i2]]-po['ft'], 0, None)**2)
            t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
            if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
            fo = opt_from(kind, po, W0t, b1t, dict(c=c, m=m), f)
            tp.append(dict(kind=kind, gpu=g, code=k[0], bench=k[2], reg=regret(f, E, fo), err=abs(fo-fs_)))
HO = pd.DataFrame(ho); TP = pd.DataFrame(tp)
def summ(x):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (10000, len(x))); m = x[idx].mean(1)
    return dict(n=len(x), mean=float(x.mean()), med=float(np.median(x)), p90=float(np.quantile(x, .9)), max=float(x.max()),
                ci=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])
O['pred'] = {}
for kind in ('hinge', 'phys'):
    O['pred'][kind] = dict(insample=summ(X[X.kind == kind].reg_in), heldout=summ(HO[HO.kind == kind].reg), heldout_err=float(HO[HO.kind == kind].err.mean()),
                           twopoint=summ(TP[TP.kind == kind].reg), twopoint_err=float(TP[TP.kind == kind].err.mean()))
    j = TP[TP.kind == kind].merge(md[['code', 'gpu', 'bench', 'reg_tab', 'reg_2pt']], on=['code', 'gpu', 'bench'])
    O['pred'][kind]['twopoint_minus_tab'] = [float((j.reg-j.reg_tab).mean())] + summ(j.reg-j.reg_tab)['ci']
    O['pred'][kind]['twopoint_minus_old2pt'] = [float((j.reg-j.reg_2pt).mean())] + summ(j.reg-j.reg_2pt)['ci']
    O['pred'][kind]['twopoint_max_by'] = j.sort_values('reg').iloc[-1][['gpu', 'bench']].tolist()
    hj = HO[HO.kind == kind].merge(md[['code', 'gpu', 'bench', 'reg_ho_model']], on=['code', 'gpu', 'bench'])
    O['pred'][kind]['heldout_minus_persweep'] = [float((hj.reg-hj.reg_ho_model).dropna().mean())] + summ((hj.reg-hj.reg_ho_model).dropna())['ci']

# ---------------- (3) uncertainty: bootstrap over workloads for shared parameters (phys and hinge)
B = 120; O['shared_ci'] = {}
for kind in ('hinge', 'phys'):
    for g in G:
        p_full, K = FITS[(kind, g)]; data = [(S[k]['f'], S[k]['W']) for k in K]
        ftg = np.arange(p_full['ft']-90, p_full['ft']+91, 10.); sg = p_full['s']*np.exp(np.linspace(-1, 1, 9))
        fts, ss = [], []
        for _ in range(B):
            idx = rng.integers(0, len(K), len(K)); pb = fit(kind, [data[i] for i in idx], ftg, sg); fts.append(pb['ft']); ss.append(pb['s'])
        O['shared_ci'][f'{kind}|{g}'] = dict(ft=[float(np.quantile(fts, .025)), float(np.quantile(fts, .975))],
                                            s_rel=[float(np.quantile(ss, .025)/p_full['s']), float(np.quantile(ss, .975)/p_full['s'])])

# per-sweep bootstrap (residual) of f*, Pi, Lambda, C under the per-sweep model, and of held-out predictions (for Fig. 1c)
ci_rows = []
for _, r in md.iterrows():
    v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']; E = W/P; fs_ = f[np.argmin(E)]
    p = fit_hinge(f, W); q = fit_perf(f, P); rw = W-W_hinge(p, f); tau = 1/P; rt = tau-tau_model(q, f)
    mask = np.abs(f-fs_) > 0.2*fs_; has_ho = (f[mask] < fs_).sum() >= 3 and (f[mask] > fs_).sum() >= 3 and mask.sum() >= 8
    vals = {'f': [], 'Pi': [], 'Lam': [], 'C': [], 'fho': []}
    for _ in range(150):
        Wb = W_hinge(p, f)+rng.choice(rw, len(f)); tb = tau_model(q, f)+rng.choice(rt, len(f))
        pb = fit_hinge(f, Wb); qb = fit_perf(f, 1/tb)
        vals['f'].append(model_opt(pb, qb, f.min(), f.max()))
        if pb['a2'] > 0:
            Pi = pb['W0']/(pb['a2']*pb['ft']**2); fe = pb['ft']*np.sqrt(1+Pi)
            vals['Pi'].append(Pi); vals['C'].append(pb['a2']*fe**2/W_hinge(pb, fe))
        vals['Lam'].append(pb['W0']*(qb['c']/qb['m'] if qb['m'] > 0 else np.inf)/(pb['b1']*pb['ft']**2))
        if has_ho:
            ph = fit_hinge(f[mask], Wb[mask]); qh = fit_perf(f[mask], 1/tb[mask]); vals['fho'].append(model_opt(ph, qh, f.min(), f.max()))
    q2 = lambda a: (float(np.quantile(a, .025)), float(np.quantile(a, .975))) if len(a) else (np.nan, np.nan)
    rr = dict(code=r.code, gpu=r.gpu, bench=r.bench)
    for kk in vals: rr[kk+'_lo'], rr[kk+'_hi'] = q2(np.array(vals[kk])[np.isfinite(vals[kk])])
    ci_rows.append(rr)
CI = pd.DataFrame(ci_rows); CI.to_csv('./ci_sweeps.csv', index=False)
m2 = md.merge(CI, on=['code', 'gpu', 'bench'])
O['ci'] = dict(f_width_med=float((m2.f_hi-m2.f_lo).median()), Pi_relwidth_med=float(((m2.Pi_hi-m2.Pi_lo)/m2.Pi).median()),
               C_relwidth_med=float(((m2.C_hi-m2.C_lo)/m2.C).median()), Lam_lo_min=float(m2.Lam_lo.min()),
               fho_width_med=float((m2.fho_hi-m2.fho_lo).median()),
               fstar_in_hoci=float(((m2.fstar >= m2.fho_lo-1e-9) & (m2.fstar <= m2.fho_hi+1e-9))[m2.fho_lo.notna()].mean()))

# ---------------- (4) node-level optimum: W0 -> W0 + Delta (closed form and measured)
node = {}
for D in (0, 50, 100):
    sh = {}
    for g in G:
        s = md[md.gpu == g]; fe = np.sqrt(s.ft**2+(s.W0+D)/s.a2); sh[g] = float(np.median(fe))
    node[D] = sh
O['node_eq5_med'] = node

# ---------------- (10) throughput-constrained optimum: min E s.t. tau <= (1+x) tau(f_max)
tc = {}
for x in (0.02, 0.05, 0.10):
    sv, ls, viol, ov = [], [], 0, []
    for _, r in md.iterrows():
        v = S[(r.code, r.gpu, r.bench)]; f, W, P = v['f'], v['W'], v['P']; E = W/P; q = dict(c=r.c, m=r.m)
        tmax = 1/P[-1]; denom = (1+x)*tmax-q['m']; fx = q['c']/denom if denom > 0 else f.max()
        fstar = float(np.clip(max(r.fmodel, fx), f.min(), f.max()))
        Eh = np.interp(fstar, f, E); Ph = np.interp(fstar, f, P)
        sv.append(1-Eh/E[-1]); ls.append(1-Ph/P[-1]); viol += int(1-Ph/P[-1] > x+0.01)
        # measured constrained optimum on the grid (with linear interpolation of P)
        ok = P >= P[-1]/(1+x); Ebest = E[ok].min(); ov.append(Eh/Ebest-1)
    tc[x] = dict(save_med=float(np.median(sv)), loss_med=float(np.median(ls)), violations=viol, n=len(md),
                 overhead_vs_measured_constrained_mean=float(np.mean(ov)))
O['tput_constrained'] = tc

json.dump(O, open('./numbers_ext.json', 'w'), indent=1, default=float)
X.to_csv('./ext_sweeps.csv', index=False); HO.to_csv('./ext_heldout.csv', index=False); TP.to_csv('./ext_twopoint.csv', index=False)
print(json.dumps({k: O[k] for k in ['hier', 'resid_ac1_median', 'pred', 'ci', 'node_eq5_med', 'tput_constrained']}, indent=1, default=lambda z: round(float(z), 4)))
print(json.dumps(O['shared_ci'], indent=0, default=float)[:1500])
