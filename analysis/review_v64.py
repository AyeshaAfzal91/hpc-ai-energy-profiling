"""v64 analyses on existing data, answering the fourth review round (no new measurements).
 (1) Table V, AMBER TRPCage on the H200: is the two-point clock (1960 MHz) inside the delivered range of that sweep?
     Overhead if the selection is clipped to 1845 MHz (the Hopper plateau onset seen in other sweeps); count of
     Hopper MD sweeps in which the plateau filter removed points.
 (2) Cubic term of Eq. 2 on the compute-bound branch: exact optimum of (W0+b1 f+a2 x^2+(a2/ft) x^3)/f, x=(f-ft)+,
     against f_t sqrt(1+Pi), as a function of the quadratic optimum u=f_cb/f_t (b1 cancels).
 (3) Repeated runs that the public dataset does hold: L4 Pi and Triad (low clocks run twice), L40 Pi.
     Relative difference of energy per unit of work between repeats; effect of averaging repeats on the measured optimum.
 (4) Intercept a0 of a2 = a0 + kappa b1 per NVIDIA GPU (MD workloads): bootstrap over workloads.
 (5) Held-out bootstrap intervals of the optimum: coverage as reported, widened by one sweep step, and the factor
     that gives 95% coverage.
 (6) Power-cap workload counts (76 = 72 MD + 4 FIRESTARTER).
Usage: python review_v64.py <dataset-root>   -> numbers_v64.json"""
import os, sys, re, glob, json, numpy as np, pandas as pd
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else '/home/claude/dataset'
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from core import load, clean, energy_curve, regret
from scipy.optimize import brentq
O = {}
d = load(); fr = d[d['mode'] == 'frequency']; R = pd.read_csv('results.csv')

# (1) TRPCage on the H200
s = fr[(fr.gpu == 'H200') & (fr.code == 'AMBER') & (fr.bench == 'TRPCage')]
k, rm = clean(s); f, E = energy_curve(k); f = f.astype(float); E = np.asarray(E)
cut = []
for g in ['H100', 'H200']:
    for (c, b), x in fr[(fr.gpu == g) & (fr.code != 'FIRESTARTER')].groupby(['code', 'bench']):
        kk, oo = clean(x); cut.append(len(oo) > 0)
O['trpcage'] = dict(kept_max=float(f.max()), removed=[float(v) for v in rm.setting], r_1960=100*regret(f, E, 1960.38),
                    r_1845=100*regret(f, E, 1845.), r_table=100*regret(f, E, 1095.),
                    hopper_md_sweeps_with_plateau=int(sum(cut)), hopper_md_sweeps=len(cut),
                    perf_gain_1845_1980=float(k.perf.iloc[-1]/np.interp(1845, f, k.perf.values)-1),
                    power_gain_1845_1980=float(k.power.iloc[-1]/np.interp(1845, f, k.power.values)-1))

# (2) cubic term, compute-bound branch, in units f_t = 1, a2 = 1 (b1 cancels from d/df of W/f)
def u_cubic(Pi):
    g = lambda x: (x-1)**2+(x-1)**3; gp = lambda x: 2*(x-1)+3*(x-1)**2
    return brentq(lambda x: x*gp(x)-g(x)-Pi, 1.0, 10.0)
tab = {}
for u in [1.05, 1.1, 1.2, 1.3, 1.5, 1.72, 2.0]:
    Pi = u*u-1; uc = u_cubic(Pi); tab[str(u)] = dict(Pi=Pi, u_cubic=uc, rel=100*(uc/u-1))
O['cubic_bound'] = tab

# (3) repeats on the L4 and L40
def l4_runs():
    rows = []
    for pat, kind in [(f'{ROOT}/Pi-sweep/**/*powerlog.csv', 'pi'), (f'{ROOT}/BabelStream-sweep/build/**/*powerlog.csv', 'stream')]:
        for pl in glob.glob(pat, recursive=True):
            dd = os.path.dirname(pl); name = os.path.basename(dd)
            gpu = 'L40' if 'L40' in name else ('L4' if 'L4' in name else None)
            m = re.search(r'Freq(\d+)-(\d+)', name)
            if gpu is None or not m or 'PowerCAP' in name or m.group(1) != {'L4': '6251', 'L40': '9001'}[gpu]: continue
            p = pd.read_csv(pl, skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
            W = pd.to_numeric(p['power.draw [W]'].astype(str).str.replace('W', ''), errors='coerce')
            U = pd.to_numeric(p['utilization.gpu [%]'].astype(str).str.replace('%', ''), errors='coerce')
            perf = np.nan
            for fo in glob.glob(dd+'/*output*'):
                t = open(fo).read()
                if kind == 'pi':
                    mm = re.search(r'Execution time \(s\):\s*([\d.]+)', t)
                    if mm: perf = 1/float(mm.group(1))
                else:
                    mm = re.search(r'^Triad,(\d+),(\d+),(\d+),([\d.]+),([\d.eE-]+),([\d.eE-]+),([\d.eE-]+)', t, re.M)
                    if mm: perf = 3*int(mm.group(2))*int(mm.group(3))/float(mm.group(7))/1e9
            rows.append(dict(gpu=gpu, kind=kind, s=int(m.group(2)), W=W[U >= 85].mean(), perf=perf, dir=name))
    return pd.DataFrame(rows).drop_duplicates(subset=['gpu', 'kind', 'dir']).dropna(subset=['W', 'perf'])
L = l4_runs(); L['E'] = L.W/L.perf
rep = {}
for (g, kd), x in L.groupby(['gpu', 'kind']):
    if kd == 'stream' and g == 'L40': continue
    grp = x.groupby('s'); dup = grp.filter(lambda y: len(y) > 1)
    rel = dup.groupby('s').E.agg(lambda y: (y.max()-y.min())/y.mean()*100)
    one = x.sort_values('dir').groupby('s').head(1).sort_values('s'); avg = x.groupby('s').E.mean()
    rep[f'{g}_{kd}'] = dict(runs=len(x), clocks=int(x.s.nunique()), repeated_clocks=int(len(rel)),
                           median_rel_diff=float(rel.median()) if len(rel) else None, max_rel_diff=float(rel.max()) if len(rel) else None,
                           opt_first_run=int(one.s.values[np.argmin(one.E.values)]), opt_mean=int(avg.index[np.argmin(avg.values)]),
                           E_at_first_opt_vs_mean_min=float(avg.loc[one.s.values[np.argmin(one.E.values)]]/avg.min()-1)*100)
O['repeats'] = rep

# (4) a0 per NVIDIA GPU, bootstrap over workloads
rng = np.random.default_rng(1); a0 = {}
for g in ['A40', 'A100', 'H100', 'H200']:
    x = R[(R.gpu == g) & (R.code != 'FIRESTARTER')]; b = x.b1.values; a = x.a2.values
    fitc = lambda i: np.polyfit(b[i], a[i], 1)
    est = fitc(np.arange(len(b))); bs = np.array([fitc(rng.integers(0, len(b), len(b))) for _ in range(4000)])
    a0[g] = dict(n=len(b), a0=float(est[1]), lo=float(np.percentile(bs[:, 1], 2.5)), hi=float(np.percentile(bs[:, 1], 97.5)),
                 p_le0=float((bs[:, 1] <= 0).mean()), a0_share_median=float(np.median(est[1]/a)))
O['a0'] = a0

# (5) coverage of the held-out intervals
C = pd.read_csv('ci_sweeps.csv'); M = R.merge(C, on=['code', 'gpu', 'bench'])
M = M[(M.code != 'FIRESTARTER') & M.fho_lo.notna() & M.reg_ho_model.notna()]
steps = []
for _, r in M.iterrows():
    x = fr[(fr.gpu == r.gpu) & (fr.code == r.code) & (fr.bench == r.bench)]; kk, _ = clean(x); ff = np.sort(kk.setting.values.astype(float))
    i = np.argmin(np.abs(ff-r.fstar)); steps.append(np.max(np.diff(ff)[max(i-1, 0):i+1]))
M['step'] = steps; cen = (M.fho_lo+M.fho_hi)/2; hw = (M.fho_hi-M.fho_lo)/2
cov = lambda k, add: float(((M.fstar >= cen-k*hw-add) & (M.fstar <= cen+k*hw+add)).mean())
ks = np.linspace(1, 10, 181); kk95 = next(k for k in ks if cov(k, 0) >= 0.95)
O['coverage'] = dict(n=len(M), as_reported=cov(1, 0), plus_step=cov(1, M.step), k95=float(kk95),
                     median_width=float((2*hw).median()), median_width_plus_step=float((2*hw+2*M.step).median()),
                     median_width_k95=float((2*kk95*hw).median()))

# (6) caps
c = pd.read_csv('caps.csv'); md = c[c.code != 'FIRESTARTER']
O['caps'] = dict(total=len(c), md=len(md), firestarter=int((c.code == 'FIRESTARTER').sum()),
                 unreach_md=int((~md.reach).sum()), reach_md=int(md.reach.sum()))
json.dump(O, open('numbers_v64.json', 'w'), indent=1)
print(json.dumps(O, indent=1))
