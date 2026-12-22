"""v57 checks on existing data (no new runs).
(1) Cap equivalence: for every binding power-cap run of an NVIDIA workload (power-cap mode, cap run below 97% of the
    uncapped power, throughput inside the locked-clock range), invert the locked-clock throughput curve to the clock
    with the same throughput and compare the capped power with the locked-clock power there. -> numbers_cap_equiv.json
(2) Clock table beyond MD: apply the per-GPU table built from the MD workloads (median measured optimum) to the
    FIRESTARTER sweeps on A40-H200. -> numbers_fs_table.json
Usage: python review_v57.py   (run in this folder; uses runs_all.csv and results.csv)"""
import os, sys, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from core import load, clean, energy_curve

d = load(); fr = d[d['mode'] == 'frequency']; pc = d[d['mode'] == 'powercap']
rows = []
for (code, g, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    c = pc[(pc.code == code) & (pc.gpu == g) & (pc.bench == bench)]
    if len(c) == 0 or g == 'MI300X': continue           # MI300X throughput is not monotone in the clock
    k, _ = clean(s); k = k.sort_values('setting'); f = k.setting.values.astype(float); P = k.perf.values; W = k.power.values
    o = np.argsort(P); Wunc = c.power.max()
    for _, r in c.iterrows():
        if r.perf < P.min() or r.perf > P.max() or r.power > 0.97*Wunc: continue
        fi = np.interp(r.perf, P[o], f[o]); rows.append(dict(code=code, gpu=g, bench=bench, ratio=r.power/np.interp(fi, f, W)))
R = pd.DataFrame(rows); R['md'] = R.code != 'FIRESTARTER'
json.dump(dict(n_md=int(R.md.sum()), n_md_workloads=int(R[R.md].groupby(['gpu', 'bench', 'code']).ngroups),
               md_q=R[R.md].ratio.quantile([.25, .5, .75]).tolist(), n_fs=int((~R.md).sum()),
               fs_q=R[~R.md].ratio.quantile([.25, .5, .75]).tolist(), per_gpu=R[R.md].groupby('gpu').ratio.median().to_dict()),
          open('numbers_cap_equiv.json', 'w'), indent=1)

Rr = pd.read_csv('results.csv'); out = []
for g in ['A40', 'A100', 'H100', 'H200']:
    tab = Rr[(Rr.gpu == g) & (Rr.code != 'FIRESTARTER')].fstar.median()
    k, _ = clean(fr[(fr.code == 'FIRESTARTER') & (fr.gpu == g)]); fe, E = energy_curve(k); fe = np.asarray(fe, float); E = np.asarray(E)
    out.append(dict(gpu=g, table=float(tab), fs_opt=float(fe[np.argmin(E)]), overhead=float(np.interp(tab, fe, E)/E.min()-1),
                    default=float(E[-1]/E.min()-1), saving_table=float(1-np.interp(tab, fe, E)/E[-1])))
json.dump(out, open('numbers_fs_table.json', 'w'), indent=1); print(json.dumps(out, indent=1))
