"""Warm-up drift in the artifact clock sweeps: power in the first vs. last third of each run (high-utilization samples),
and whether the measured optimum moves when only the second half of each run is used. Writes numbers_warmup.json."""
import sys, os, re, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
ROOT = sys.argv[1] if len(sys.argv) > 1 else '../work/data/repo'
KN = ['FactorIX_NVE','FactorIX_NPT','JAC_NVE','JAC_NPT','Cellulose_NVE','Cellulose_NPT','STMV_NVE','STMV_NPT','nucleosome',
      'TRPCage','myoglobin','2md_start0','FL_md1_berendsen','PI_large_test','eag1','rnanvt','stmv_pme_nvt']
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
rows = []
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
            if code == 'FIRESTARTER': bench, thr = 'FIRESTARTER', 95.
            else:
                c = [k for k in KN if stem.startswith(k+'_')]
                if not c: continue
                bench, thr = max(c, key=len), 85.
            P, U = read_log(os.path.join(sd, pl)); h = P[U >= thr]
            if len(h) < 30: continue
            n = len(h)
            rows.append(dict(code=code, gpu=gpu, bench=bench, setting=setting, n=n, p_all=h.mean(),
                             p_first=h[:n//3].mean(), p_last=h[-n//3:].mean(), p_half2=h[n//2:].mean()))
U = pd.DataFrame(rows); U['drift'] = U.p_last/U.p_first-1
md = U[U.code != 'FIRESTARTER']
O = dict(n_runs=int(len(md)), drift_median=float(md.drift.median()), drift_p90=float(md.drift.quantile(.9)),
         drift_p10=float(md.drift.quantile(.1)), drift_by_gpu={g: float(x.drift.median()) for g, x in md.groupby('gpu')},
         half2_vs_all_median=float((md.p_half2/md.p_all-1).median()))
d = load(); fr = d[(d['mode'] == 'frequency') & d.gpu.isin(['A40', 'A100', 'H100', 'H200'])]
shift, regs = [], []
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, _ = clean(s)
    u = U[(U.code == code) & (U.gpu == gpu) & (U.bench == bench)][['setting', 'p_half2', 'p_all']]
    k2 = k.merge(u, on='setting', how='left')
    if k2.p_half2.isna().any(): continue
    f = k2.setting.values.astype(float)
    E1 = k2.p_all.values/k2.perf.values; E2 = k2.p_half2.values/k2.perf.values
    f1, f2 = f[np.argmin(E1)], f[np.argmin(E2)]
    shift.append(abs(f2-f1)); regs.append(regret(f, E2, f1))
shift = np.array(shift)
O.update(n_sweeps=int(len(shift)), n_moved=int((shift > 0).sum()), max_shift=float(shift.max()) if len(shift) else None,
         mean_cost=float(np.mean(regs)), max_cost=float(np.max(regs)))
json.dump(O, open('numbers_warmup.json', 'w'), indent=1); print(json.dumps(O, indent=1))
