"""Review fixes (v23): (1) segment model of [afzal2026sweet] minimized numerically, in-sample and held-out;
(2) share of nvidia-smi samples removed by the utilization filter, and effect of using all samples on the measured optima.
Writes numbers_review.json."""
import sys, os, re, json; sys.path.insert(0, '.')
from core import *

d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv')
O = {}; rng = np.random.default_rng(7)
def summ(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    idx = rng.integers(0, len(x), (10000, len(x))); m = x[idx].mean(1)
    return dict(n=int(len(x)), mean=float(x.mean()), med=float(np.median(x)), p90=float(np.quantile(x, .9)), max=float(x.max()),
                ci=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])

def W_seg(sg, f):
    return np.where(f < sg['ft'], sg['W0']+sg['b1']*f, sg['W0h']+sg['a1']*f+sg['a2']*(f-sg['ft'])**2)
def seg_opt(sg, f, q=None):
    g = np.linspace(f.min(), f.max(), 8001)
    tau = 1/g if q is None else tau_model(q, g)
    return float(g[np.argmin(W_seg(sg, g)*tau)])

# ---------------- (1) segment model, numerical optimum
rows = []
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, _ = clean(s); f = k.setting.values.astype(float); W = k.power.values; P = k.perf.values; E = W/P
    if len(f) < 6: continue
    fs_ = f[np.argmin(E)]
    sg = fit_segments(f, W, 3); q = fit_perf(f, P)
    r = dict(code=code, gpu=gpu, bench=bench, md=code != 'FIRESTARTER',
             reg_in_lin=regret(f, E, seg_opt(sg, f)), reg_in_perf=regret(f, E, seg_opt(sg, f, q)),
             err_in_perf=abs(seg_opt(sg, f, q)-fs_), reg_ho_perf=np.nan, reg_ho_lin=np.nan)
    mask = np.abs(f-fs_) > 0.2*fs_
    if code != 'FIRESTARTER' and (f[mask] < fs_).sum() >= 3 and (f[mask] > fs_).sum() >= 3 and mask.sum() >= 8:
        sgh = fit_segments(f[mask], W[mask], 3); qh = fit_perf(f[mask], P[mask])
        r['reg_ho_perf'] = regret(f, E, seg_opt(sgh, f, qh)); r['reg_ho_lin'] = regret(f, E, seg_opt(sgh, f))
    rows.append(r)
X = pd.DataFrame(rows)
O['segment'] = dict(insample_linperf=summ(X.reg_in_lin), insample_perfmodel=summ(X.reg_in_perf),
                    insample_err=float(X.err_in_perf.mean()),
                    heldout_perfmodel=summ(X.reg_ho_perf), heldout_linperf=summ(X.reg_ho_lin))
# paired vs hinge full model held-out (same sweeps)
Rm = R[R.code != 'FIRESTARTER'][['code', 'gpu', 'bench', 'reg_ho_model', 'reg_model']]
J = X.merge(Rm, on=['code', 'gpu', 'bench']).dropna(subset=['reg_ho_perf', 'reg_ho_model'])
dd = (J.reg_ho_perf-J.reg_ho_model).values
idx = rng.integers(0, len(dd), (10000, len(dd))); m = dd[idx].mean(1)
O['segment']['heldout_paired_seg_minus_hinge'] = [float(dd.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975)), int(len(dd))]
JA = X.merge(R[['code', 'gpu', 'bench', 'reg_model']], on=['code', 'gpu', 'bench'])
O['segment']['n_insample'] = int(len(JA)); O['segment']['hinge_insample_same'] = summ(JA.reg_model)

# ---------------- (2) utilization filter
ROOT = os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'dataset', 'Freq-sweep')
KN = ['FactorIX_NVE', 'FactorIX_NPT', 'JAC_NVE', 'JAC_NPT', 'Cellulose_NVE', 'Cellulose_NPT', 'STMV_NVE', 'STMV_NPT', 'nucleosome',
      'TRPCage', 'myoglobin', '2md_start0', 'FL_md1_berendsen', 'PI_large_test', 'eag1', 'rnanvt', 'stmv_pme_nvt']
def read_log(path):
    P, U = [], []
    with open(path, errors='ignore') as fh:
        for line in fh:
            if line.lower().startswith('timestamp'): continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 3: continue
            mp = re.search(r'([0-9.]+)', parts[1]); mu = re.search(r'([0-9.]+)', parts[2])
            if mp and mu: P.append(float(mp.group(1))); U.append(float(mu.group(1)))
    return np.array(P), np.array(U)
ur = []
for dname in sorted(os.listdir(ROOT)):
    mm = re.match(r'^(AMBER|Gromacs|FIRESTARTER)-(A40|A100|H100|H200)-frequency$', dname)
    if not mm: continue
    code = {'Gromacs': 'GROMACS'}.get(mm.group(1), mm.group(1)); gpu = mm.group(2)
    for sdir in sorted(os.listdir(os.path.join(ROOT, dname))):
        sd = os.path.join(ROOT, dname, sdir)
        if not os.path.isdir(sd): continue
        nums = re.findall(r'\d+', sdir); setting = int(nums[-1]) if nums else None
        for pl in os.listdir(sd):
            if not pl.endswith('_powerlog.csv'): continue
            stem = pl[:-len('_powerlog.csv')]
            if code == 'FIRESTARTER': bench = 'FIRESTARTER'; thr = 95.
            else:
                c = [k for k in KN if stem.startswith(k+'_')]
                if not c: continue
                bench = max(c, key=len); thr = 85.
            P, U = read_log(os.path.join(sd, pl))
            if len(P) == 0: continue
            ur.append(dict(code=code, gpu=gpu, bench=bench, setting=setting, n_all=len(P), n_keep=int((U >= thr).sum()),
                           p_all=float(P.mean()), p_keep=float(P[U >= thr].mean()) if (U >= thr).any() else np.nan))
U = pd.DataFrame(ur)
U['drop'] = 1-U.n_keep/U.n_all
O['util'] = {g: dict(median_drop=float(gg['drop'].median()), mean_drop=float(gg['drop'].mean()), p90_drop=float(gg['drop'].quantile(.9)))
             for g, gg in U[U.code != 'FIRESTARTER'].groupby('gpu')}
O['util']['all_md'] = dict(median_drop=float(U[U.code != 'FIRESTARTER']['drop'].median()), mean_drop=float(U[U.code != 'FIRESTARTER']['drop'].mean()))
# optima with all samples
shift, dE, regs = [], [], []
for (code, gpu, bench), s in fr[fr.gpu.isin(['A40', 'A100', 'H100', 'H200'])].groupby(['code', 'gpu', 'bench']):
    k, _ = clean(s)
    u = U[(U.code == code) & (U.gpu == gpu) & (U.bench == bench)][['setting', 'p_all']]
    k2 = k.merge(u, on='setting', how='left')
    if k2.p_all.isna().any(): continue
    f = k2.setting.values.astype(float); E1 = k2.power.values/k2.perf.values; E2 = k2.p_all.values/k2.perf.values
    f1 = f[np.argmin(E1)]; f2 = f[np.argmin(E2)]
    shift.append(abs(f2-f1)); regs.append(regret(f, E2, f1))   # cost, under all-sample energy, of the filtered optimum
    dE.append(float(np.median(E2/E1-1)))
shift = np.array(shift)
O['util']['optima'] = dict(n=int(len(shift)), n_moved=int((shift > 0).sum()), max_shift=float(shift.max()),
                           mean_regret_of_filtered_opt=float(np.mean(regs)), max_regret=float(np.max(regs)),
                           median_energy_change=float(np.median(dE)))
json.dump(O, open('./numbers_review.json', 'w'), indent=1)
print(json.dumps(O, indent=1))
