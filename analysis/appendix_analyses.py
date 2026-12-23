"""Analyses for the appendix (v72): reviewer-requested baselines and the results the main text marks as not plotted.
  1. Held-out prediction (points within +-20% of the measured optimum withheld, >= 3 points per side, as in step3.py):
     Eq. (1) full model (check: 1.13% in the paper), kink model (Table IV) and smooth-curve baselines fitted directly to
     the energy E(f) (polynomials of degree 2 and 3 in f), each minimized over the sweep's range.
  2. Calibration size: per-GPU clock table from k randomly drawn other workloads of the same GPU (k = 1, 2, 3, 5, all),
     LOWO over the 68 NVIDIA MD sweeps, 300 draws per workload and k.
  3. Sensitivity of the optimum to W0 per sweep (Eq. (11)), from results.csv.
  4. f_t leave-one-point-out spread against points per side (ft_jackknife.csv from ft_sensitivity.py).
  5. Decode: energy overhead of clock rules over the five-clock grid (LLM-sweep/derived/fig2_fig3_decode_rows.csv).
Writes numbers_appendix.json and figs/figA_*.pdf.  Usage: python3 appendix_analyses.py <dataset-root> <figdir>"""
import os, sys, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from core import load, clean, fit_hinge, fit_perf, model_opt, regret, energy_curve, W_hinge, tau_model
from core import fit_kink
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT, FIG = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'TeX Gyre Termes'], 'mathtext.fontset': 'stix',
 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.linewidth': 0.5,
 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.4,
 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'legend.frameon': False})
G = ['A40', 'A100', 'H100', 'H200', 'B300', 'MI300X']; COL = dict(zip(G, ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#b5179e']))
N = {}
d = load(); fr = d[d['mode'] == 'frequency']; R = pd.read_csv('results.csv')

# ---------- 1. held-out baselines
def kink_opt(pk, q, lo, hi):
    g = np.linspace(lo, hi, 4001); x = np.clip(g-pk['ft'], 0, None)
    W = pk['W0']+pk['b1']*g+pk['delta']*x+pk['a2']*x**2
    return float(g[np.argmin(W*tau_model(q, g))])
rows = []
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    if code == 'FIRESTARTER' or not len(R[(R.code == code) & (R.gpu == gpu) & (R.bench == bench)]): continue
    k, _ = clean(s); f = k.setting.values.astype(float); W = k.power.values; P = k.perf.values; E = W/P
    lo, hi = f.min(), f.max(); fstar = f[np.argmin(E)]
    q = fit_perf(f, P); r = dict(code=code, gpu=gpu, bench=bench, reg_kink_in=regret(f, E, kink_opt(fit_kink(f, W), q, lo, hi)))
    mask = np.abs(f-fstar) > 0.2*fstar; nb = (f[mask] < fstar).sum(); na = (f[mask] > fstar).sum()
    if nb >= 3 and na >= 3 and mask.sum() >= 8:
        fm, Wm, Pm, Em = f[mask], W[mask], P[mask], E[mask]; qh = fit_perf(fm, Pm); g = np.linspace(lo, hi, 4001)
        r['reg_ho_hinge'] = regret(f, E, model_opt(fit_hinge(fm, Wm), qh, lo, hi))
        r['reg_ho_kink'] = regret(f, E, kink_opt(fit_kink(fm, Wm), qh, lo, hi))
        for deg in (2, 3):
            c = np.polyfit(fm, Em, deg); r[f'reg_ho_poly{deg}'] = regret(f, E, float(g[np.argmin(np.polyval(c, g))]))
    rows.append(r)
H = pd.DataFrame(rows); ho = H.dropna(subset=['reg_ho_hinge'])
N['heldout'] = {c: dict(n=int(ho[c].notna().sum()), mean=float(ho[c].mean()), median=float(ho[c].median()), max=float(ho[c].max()))
                for c in ['reg_ho_hinge', 'reg_ho_kink', 'reg_ho_poly2', 'reg_ho_poly3']}
N['kink_insample_mean_md'] = float(H.reg_kink_in.mean())
H.to_csv('appendix_heldout.csv', index=False)

# ---------- 2. calibration size
S = {}
for (code, gpu, bench), s in fr.groupby(['code', 'gpu', 'bench']):
    if code == 'FIRESTARTER': continue
    k, _ = clean(s); S[(code, gpu, bench)] = energy_curve(k)
md = R[(R.code != 'FIRESTARTER') & R.gpu.isin(['A40', 'A100', 'H100', 'H200'])].reset_index(drop=True)
rng = np.random.default_rng(7); KS = [1, 2, 3, 5, 'all']; cal = {str(k_): [] for k_ in KS}
for i, row in md.iterrows():
    oth = md[(md.gpu == row.gpu) & (md.index != i)].fstar.values; f, E = S[(row.code, row.gpu, row.bench)]
    for k_ in KS:
        if k_ == 'all': cal['all'].append(regret(f, E, np.median(oth))); continue
        cal[str(k_)].append(np.mean([regret(f, E, np.median(rng.choice(oth, k_, replace=False))) for _ in range(300)]))
N['calibration'] = {k_: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v)) for k_, v in cal.items()}

# ---------- 3. sensitivity
mdall = R[R.code != 'FIRESTARTER']; N['sens_median'] = float(mdall.elast.median()); N['sens_range'] = [float(mdall.elast.min()), float(mdall.elast.max())]

# ---------- 4. f_t jackknife
J = pd.read_csv('ft_jackknife.csv')

# ---------- 5. decode clock rules
der = pd.read_csv(f'{ROOT}/LLM-sweep/derived/fig2_fig3_decode_rows.csv', low_memory=False); der['L'] = der.output_tokens_per_sample
c = der[der.sweep_type == 'clock']; K = ['arch', 'L', 'batch_size']
gg = c.groupby(K+['sm_clock_mhz_target']).agg(e=('energy_per_token_mj', 'mean'), tp=('tokens_per_sec', 'mean')).reset_index()
dec = []
for _, w in gg.groupby(K):
    if len(w) != 5: continue
    w = w.sort_values('sm_clock_mhz_target'); f = w.sm_clock_mhz_target.values; e = w.e.values; tp = w.tp.values
    f95 = f[np.argmax(tp >= 0.95*tp.max())]; o = dict(rule95=e[f == f95][0]/e.min()-1, exact=bool(f95 == f[e.argmin()]))
    for x in (390, 780, 1185, 1590, 1980): o[f'fix{x}'] = e[f == x][0]/e.min()-1
    dec.append(o)
Dd = pd.DataFrame(dec); N['decode'] = {c_: float(Dd[c_].mean()) for c_ in Dd.columns if c_ != 'exact'}; N['decode']['exact'] = int(Dd.exact.sum()); N['decode']['n'] = len(Dd)
json.dump(N, open('numbers_appendix.json', 'w'), indent=1)
print(json.dumps(N, indent=1))

# ---------- figures (one file per panel)
def save(fig, name): fig.savefig(f'{FIG}/{name}.pdf'); plt.close(fig)
# (a) held-out baselines
fig, a = plt.subplots(figsize=(2.2, 1.6)); labs = ['Eq. (1)', 'kink', 'poly. 2', 'poly. 3']; cols = ['reg_ho_hinge', 'reg_ho_kink', 'reg_ho_poly2', 'reg_ho_poly3']
for j, c_ in enumerate(cols):
    v = 100*ho[c_].dropna().values; a.scatter(j+np.random.default_rng(j).uniform(-0.18, 0.18, len(v)), v, s=4, color='0.6', lw=0)
    a.plot([j-0.3, j+0.3], [v.mean()]*2, color='#191919', lw=1.2); a.text(j, min(v.max(), 19)+0.6, f'{v.mean():.2f}', ha='center', fontsize=6.5)
a.set_xticks(range(4)); a.set_xticklabels(labs); a.set_ylabel('held-out overhead [%]'); a.set_ylim(-0.5, 21); a.grid(axis='x', visible=False)
save(fig, 'figA_heldout')
# (b) calibration size
fig, a = plt.subplots(figsize=(2.2, 1.6)); xs = [1, 2, 3, 5, 6.5]; ys = [100*N['calibration'][str(k_)]['mean'] for k_ in KS]
a.plot(xs, ys, 'o-', color='#257de0', ms=3, lw=1)
for x, y in zip(xs, ys): a.text(x, y+0.12, f'{y:.2f}', ha='center', fontsize=6.5)
a.set_xticks(xs); a.set_xticklabels(['1', '2', '3', '5', 'all']); a.set_xlabel('calibration workloads per GPU'); a.set_ylabel('table overhead [%]')
a.set_ylim(0, max(ys)+0.6); save(fig, 'figA_calib')
# (c) sensitivity per GPU
fig, a = plt.subplots(figsize=(2.2, 1.6))
for j, g_ in enumerate([g_ for g_ in G if g_ in set(mdall.gpu)]):
    v = mdall[mdall.gpu == g_].elast.values; a.scatter(j+np.random.default_rng(j).uniform(-0.15, 0.15, len(v)), v, s=6, color=COL[g_], lw=0)
a.axhline(N['sens_median'], color='#191919', ls='--', lw=0.7); a.text(-0.4, N['sens_median']+0.012, f"median {N['sens_median']:.2f}", fontsize=6.5)
a.set_xticks(range(len([g_ for g_ in G if g_ in set(mdall.gpu)]))); a.set_xticklabels([g_ for g_ in G if g_ in set(mdall.gpu)], rotation=30)
a.set_ylabel(r'$\partial\ln f^*_E/\partial\ln W_0$'); a.grid(axis='x', visible=False); save(fig, 'figA_sens')
# (d) f_t jackknife
fig, a = plt.subplots(figsize=(2.2, 1.6))
a.scatter(J.min_side, J.spread, s=6, color='#6a4ce2', lw=0); a.set_xlabel('points on the sparser side of $f_t$'); a.set_ylabel(r'$f_t$ spread, drop one point [MHz]')
save(fig, 'figA_ftjack')
# (e) decode rules
fig, a = plt.subplots(figsize=(2.2, 1.6)); labs = ['95% rule', '390', '780', '1185', '1590', '1980']; cols = ['rule95', 'fix390', 'fix780', 'fix1185', 'fix1590', 'fix1980']
v = [100*N['decode'][c_] for c_ in cols]; a.bar(range(6), v, color=['#f47230']+['0.65']*5, width=0.6)
for j, y in enumerate(v): a.text(j, y+0.6, f'{y:.1f}', ha='center', fontsize=6.5)
a.set_xticks(range(6)); a.set_xticklabels(labs, rotation=30); a.set_ylabel('decode energy overhead [%]'); a.set_xlabel('fixed clock [MHz]', fontsize=7)
a.grid(axis='x', visible=False); save(fig, 'figA_decode')
