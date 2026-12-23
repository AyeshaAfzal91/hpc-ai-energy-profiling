"""Idle-gap corollary (Section III-F): compute-bound kernels of time K/f alternate with idle gaps H at the locked clock.
E(f) = W(f) K/f + (I0 + i1 f) H,  Gamma = (i1 f_t / W0) (H f_t / K),
f* = f_t sqrt((1+Pi)/(1+Gamma Pi)) for Gamma <= 1, f_t / sqrt(Gamma) otherwise.
Checks: symbolic stationarity and convexity; brute force over 400 random parameter sets.
Data: idle-power slope i1 from P0, zero-utilization samples of the default-clock GROMACS logs
(median power at clocks >= 1400 MHz minus at <= 450 MHz, over the clock difference).
Usage: python idle_gap.py <dataset-root>     Writes numbers_idlegap.json."""
import sys, glob, json, numpy as np, pandas as pd, sympy as sp

f, ft, W0, b1, a2, K, H, i1, I0 = sp.symbols('f f_t W0 b1 a2 K H i1 I0', positive=True)
Eab = (W0 + b1*f + a2*(f - ft)**2)*K/f + (I0 + i1*f)*H
Ebe = (W0 + b1*f)*K/f + (I0 + i1*f)*H
Pi = W0/(a2*ft**2); Gam = i1*H*ft**2/(W0*K)
fab = ft*sp.sqrt((1 + Pi)/(1 + Gam*Pi)); fbe = ft/sp.sqrt(Gam)
print('stationary:', sp.simplify(sp.diff(Eab, f).subs(f, fab)), sp.simplify(sp.diff(Ebe, f).subs(f, fbe)))
print('convex:', sp.simplify(sp.diff(Eab, f, 2).subs(f, fab)).is_positive, sp.simplify(sp.diff(Ebe, f, 2).subs(f, fbe)).is_positive)

rng = np.random.default_rng(1); fg = np.linspace(100, 3000, 290001); dev = []
for _ in range(400):
    p = dict(ft=rng.uniform(600, 1400), W0=rng.uniform(30, 200), b1=rng.uniform(.05, .3), a2=rng.uniform(1e-5, 4e-4),
             K=1.0, H=rng.uniform(0, 3)/1000, i1=rng.uniform(0.005, 0.06), I0=50)
    W = p['W0'] + p['b1']*fg + p['a2']*np.clip(fg - p['ft'], 0, None)**2
    fnum = fg[(W*p['K']/fg + (p['I0'] + p['i1']*fg)*p['H']).argmin()]
    G = p['i1']*p['H']*p['ft']**2/(p['W0']*p['K']); P = p['W0']/(p['a2']*p['ft']**2)
    fcl = p['ft']*np.sqrt((1 + P)/(1 + G*P)) if G <= 1 else p['ft']/np.sqrt(G)
    if 110 < fcl < 2990: dev.append(abs(fcl - fnum))
print('brute force: n=%d, max deviation %.3f MHz' % (len(dev), max(dev)))

ROOT = sys.argv[1]; rows = []
for pl in glob.glob(f'{ROOT}/Voltage-stdrun/Gromacs/*/default/*_powerlog.csv'):
    g = next(x for x in ['A100', 'A40', 'H100', 'H200'] if x in pl)
    d = pd.read_csv(pl, skipinitialspace=True); d.columns = [c.strip() for c in d.columns]
    d = d[(d['pstate'].astype(str).str.strip() == 'P0') & (d['utilization.gpu [%]'] == 0)]
    rows.append(d[['clocks.current.sm [MHz]', 'power.draw [W]']].assign(gpu=g))
D = pd.concat(rows); D.columns = ['f', 'P', 'gpu']
F = pd.read_csv('fits.csv'); md = F[F.code != 'FIRESTARTER']; Hh = json.load(open('numbers_ext.json'))['hier']
out = {}
for g, d in D.groupby('gpu'):
    lo, hi = d[d.f <= 450], d[d.f >= 1400]
    i1v = (hi.P.median() - lo.P.median())/(hi.f.median() - lo.f.median())
    s = md[md.gpu == g]; W0v = float(s.W0.median()); ftg = Hh[g]['phys']['ft']
    Pim = float((s.W0/(s.a2*s.ft**2)).median()); rho = W0v/(i1v*ftg)
    out[g] = dict(n=len(d), n_lo=len(lo), n_hi=len(hi), f_lo=float(lo.f.median()), f_hi=float(hi.f.median()),
                  i1=float(i1v), W0=W0v, ft=ftg, rho_star=float(rho), Pi_med=Pim,
                  shift_vs_fcb_gap_eq_compute=float(1/np.sqrt(1 + Pim/rho) - 1))
print(pd.DataFrame(out).T.round(4))
json.dump(out, open('numbers_idlegap.json', 'w'), indent=1)
