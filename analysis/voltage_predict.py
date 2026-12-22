"""Two-point predictor with the curvature taken from voltage telemetry instead of calibration sweeps.
Same recipe as step6.py (two runs of the target near 0.55 f_t and 0.9 f_t, f_t from the other workloads),
but a2 = kappa_V * b1 with kappa_V from voltage_all.py; NVIDIA MD sweeps on A40, A100, H100, H200.
Usage: python voltage_predict.py   (needs results.csv from step3.py and voltage_all_numbers.json)
Writes numbers_voltage_pred.json."""
import sys, json; sys.path.insert(0, '.')
from core import *
d = load(); fr = d[d['mode'] == 'frequency']
R = pd.read_csv('./results.csv'); V = json.load(open('./voltage_all_numbers.json'))
GPUS = ['A40', 'A100', 'H100', 'H200']
rng = np.random.default_rng(7)
def boot(x, B=10000):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    k, rm = clean(s); S[(code, gpu, bench)] = dict(f=k.setting.values.astype(float), W=k.power.values, P=k.perf.values,
                                                   E=(k.power/k.perf).values)
md = R[(R.code != 'FIRESTARTER') & R.gpu.isin(GPUS) & R.reg_tab.notna()].copy().reset_index(drop=True)
rows = []
for idx, row in md.iterrows():
    oth = md[(md.gpu == row.gpu) & (md.index != idx)]
    fto = oth.ft.median(); kc = (oth.a2/oth.b1).median(); kv = V[row.gpu]['kappa_voltage']
    v = S[(row.code, row.gpu, row.bench)]; f, W, P, E = v['f'], v['W'], v['P'], v['E']
    i1 = np.argmin(np.abs(f-0.55*fto)); i2 = np.argmin(np.abs(f-0.9*fto))
    if i1 == i2: i2 = min(i2+1, len(f)-1)
    b1 = (W[i2]-W[i1])/(f[i2]-f[i1]); W0 = W[i1]-b1*f[i1]
    t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
    if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
    q = dict(c=c, m=m); fst = f[np.argmin(E)]
    fc = model_opt(dict(W0=W0, b1=b1, a2=kc*b1, ft=fto), q, f.min(), f.max())
    fv = model_opt(dict(W0=W0, b1=b1, a2=kv*b1, ft=fto), q, f.min(), f.max())
    rows.append(dict(gpu=row.gpu, bench=row.bench, reg_cal=regret(f, E, fc), reg_volt=regret(f, E, fv),
                     err_cal=abs(fc-fst), err_volt=abs(fv-fst), df=fv-fc))
X = pd.DataFrame(rows)
O = dict(n=int(len(X)),
         cal=dict(mean=float(X.reg_cal.mean()), ci=boot(X.reg_cal), med=float(X.reg_cal.median()), max=float(X.reg_cal.max()), err=float(X.err_cal.mean())),
         volt=dict(mean=float(X.reg_volt.mean()), ci=boot(X.reg_volt), med=float(X.reg_volt.median()), max=float(X.reg_volt.max()), err=float(X.err_volt.mean())),
         paired_volt_minus_cal=[float((X.reg_volt-X.reg_cal).mean()), *boot(X.reg_volt-X.reg_cal)],
         df_med=float(X.df.median()), df_absmax=float(X.df.abs().max()),
         by_gpu={g: dict(cal=float(x.reg_cal.mean()), volt=float(x.reg_volt.mean()), n=int(len(x))) for g, x in X.groupby('gpu')})
# A100: f_t and curvature both from the voltage alone (no calibration sweep), two runs of the target
ftv = V['A100']['ft_voltage_fit']; fm = V['A100']['fmax']; kv = (V['A100']['phiV_mean']-1)*fm/(fm-ftv)**2; o = []
for _, row in md[md.gpu == 'A100'].iterrows():
    v = S[(row.code, 'A100', row.bench)]; f, W, P, E = v['f'], v['W'], v['P'], v['E']
    i1 = np.argmin(np.abs(f-0.55*ftv)); i2 = np.argmin(np.abs(f-0.9*ftv))
    b1 = (W[i2]-W[i1])/(f[i2]-f[i1]); W0 = W[i1]-b1*f[i1]
    t1, t2 = 1/P[i1], 1/P[i2]; c = (t1-t2)/(1/f[i1]-1/f[i2]); m = t1-c/f[i1]
    if m < 0: m = 0.; c = np.mean([t1*f[i1], t2*f[i2]])
    o.append(regret(f, E, model_opt(dict(W0=W0, b1=b1, a2=kv*b1, ft=ftv), dict(c=c, m=m), f.min(), f.max())))
o = np.array(o); O['A100_voltage_only'] = dict(ft=ftv, kappa=kv, n=int(len(o)), mean=float(o.mean()), med=float(np.median(o)), max=float(o.max()))
json.dump(O, open('./numbers_voltage_pred.json', 'w'), indent=1)
print(json.dumps(O, indent=1))
