"""Data for the method-comparison plot (replaces the former method table).
Per-sweep overheads from results.csv (step3.py) and the LOWO recipe of step6.py; rows that need other
pipelines (hierarchical, window centred on the table, segment model, CPU formula) are read from the JSON
outputs of those steps. Writes methods_forest.csv (one row per method/protocol; overheads in percent)."""
import sys, json; sys.path.insert(0, '.')
from core import *
d = load(); fr = d[d['mode'] == 'frequency']; R = pd.read_csv('./results.csv')
N = json.load(open('numbers.json')); NE = json.load(open('numbers_ext.json')); NR = json.load(open('numbers_revision.json'))
NV = json.load(open('numbers_review.json')); VP = json.load(open('numbers_voltage_pred.json'))
rng = np.random.default_rng(7)
def summ(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; i = rng.integers(0, len(x), (10000, len(x))); m = x[i].mean(1)
    return dict(n=len(x), mean=100*x.mean(), lo=100*np.quantile(m, .025), hi=100*np.quantile(m, .975),
                med=100*np.median(x), p90=100*np.quantile(x, .9), max=100*x.max())
def fromjson(o, n=None):
    return dict(n=o.get('n', n), mean=100*o['mean'], lo=100*o['ci'][0] if 'ci' in o else np.nan,
                hi=100*o['ci'][1] if 'ci' in o else np.nan, med=100*o['med'], p90=100*o.get('p90', np.nan), max=100*o['max'])
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); S[(code, gpu, bench)] = (k.setting.values.astype(float), k.power.values, k.perf.values)
md = R[(R.code != 'FIRESTARTER') & R.reg_tab.notna()].copy().reset_index(drop=True)
f2 = []; ftab = []
for idx, row in md.iterrows():                                   # identical to step6.py, part 1
    oth = md[(md.gpu == row.gpu) & (md.index != idx)]; fto = oth.ft.median(); kap = (oth.a2/oth.b1).median()
    f, W, P = S[(row.code, row.gpu, row.bench)]
    i1 = np.argmin(np.abs(f-0.55*fto)); i2 = np.argmin(np.abs(f-0.9*fto))
    if i1 == i2: i2 = min(i2+1, len(f)-1)
    b1 = (W[i2]-W[i1])/(f[i2]-f[i1]); W0 = W[i1]-b1*f[i1]
    t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
    if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
    f2.append(model_opt(dict(W0=W0, b1=b1, a2=kap*b1, ft=fto), dict(c=c, m=m), f.min(), f.max())); ftab.append(oth.fstar.median())
md['f2'] = f2; md['ftab'] = ftab; use = np.abs(md.f2-md.ftab) > 150
md['reg_chk'] = np.where(use, md.reg_2pt, md.reg_tab); md['err_chk'] = np.where(use, md.err_2pt, md.err_tab)
nv = md[md.gpu != 'MI300X']
rows = [
 ('Default (highest clock)', 'in-sample', summ(R.reg_def), np.nan),
 ('CPU formula [3]', 'in-sample', fromjson(N['prior'], 69), N['prior']['err']),
 ('Transition frequency', 'in-sample', summ(R.reg_ft), np.nan),
 ('Compute-bound form', 'in-sample', summ(R.reg_eq5), R.err_eq5.mean()),
 ('Full model', 'in-sample', summ(R.reg_model), R.err_model.mean()),
 ('Segment power model [3]', 'held-out', fromjson(NV['segment']['heldout_perfmodel']), np.nan),
 ('Compute-bound form', 'held-out', summ(R[R.code != 'FIRESTARTER'].reg_ho_eq5), np.nan),
 ('Full model', 'held-out', summ(R[R.code != 'FIRESTARTER'].reg_ho_model), R[R.code != 'FIRESTARTER'].err_ho.mean()),
 ('Full model, window at table', 'held-out', fromjson(NR['ho_tablecentred']['model'], 66), NR['ho_tablecentred']['err']),
 ('Full model, hierarchical', 'held-out', fromjson(NE['pred']['hinge']['heldout']), np.nan),
 ('Two-point', 'LOWO, NVIDIA', summ(nv.reg_2pt), nv.err_2pt.mean()),
 ('Per-GPU clock table', 'LOWO, NVIDIA', summ(nv.reg_tab), nv.err_tab.mean()),
 ('Table + two-point check', 'LOWO, NVIDIA', summ(nv.reg_chk), nv.err_chk.mean()),
 ('Two-point, curvature from voltage', 'LOWO, NVIDIA', fromjson(VP['volt'], VP['n']), VP['volt']['err']),
 ('Two-point', 'LOWO, all', summ(md.reg_2pt), md.err_2pt.mean()),
 ('Per-GPU clock table', 'LOWO, all', summ(md.reg_tab), md.err_tab.mean()),
 ('Table + two-point check', 'LOWO, all', summ(md.reg_chk), md.err_chk.mean()),
]
X = pd.DataFrame([dict(method=a, protocol=b, err=e, **s) for a, b, s, e in rows])
X.to_csv('methods_forest.csv', index=False); print(X.round(2).to_string())
