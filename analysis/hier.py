"""Hierarchical (per-GPU) power models.

Both models share (f_t, s, a0) across the workloads i of one GPU and keep (W0_i, b1_i) per workload:
  'hinge': W = W0_i + b1_i*(f + s*x^2)        + a0*x^2,  x=(f-f_t)_+   (a2_i = a0 + s*b1_i, Sec. III-A)
  'phys' : W = W0_i + b1_i*f*(1 + s*x^2)       + a0*x^2                  (dynamic power b1 f (V/Vmin)^2 with
                                                                           (V/Vmin)^2 = 1 + g2 x^2, s = g2; a0 = leakage)
Given (f_t, s) both are linear in (W0_i, b1_i, a0): grid over (f_t, s), linear least squares, then local refinement.
"""
import numpy as np
from scipy.optimize import minimize


def basis(kind, f, ft, s):
    x = np.clip(f-ft, 0, None)
    g = f + s*x**2 if kind == 'hinge' else f*(1+s*x**2)
    return g, x**2


def solve_linear(kind, data, ft, s):
    """data: list of (f, W). Returns (sse, W0[], b1[], a0)."""
    n = len(data); rows = sum(len(f) for f, _ in data)
    X = np.zeros((rows, 2*n+1)); y = np.zeros(rows); r = 0
    for i, (f, W) in enumerate(data):
        g, x2 = basis(kind, f, ft, s); k = len(f)
        X[r:r+k, i] = 1; X[r:r+k, n+i] = g; X[r:r+k, 2*n] = x2; y[r:r+k] = W; r += k
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    if beta[-1] < 0:
        b2, *_ = np.linalg.lstsq(X[:, :-1], y, rcond=None); beta = np.r_[b2, 0.]
    res = y-X@beta
    return float(res@res), beta[:n], beta[n:2*n], float(beta[-1])


def fit(kind, data, ft_grid, s_grid):
    best = None
    for ft in ft_grid:
        for s in s_grid:
            sse = solve_linear(kind, data, ft, s)[0]
            if best is None or sse < best[0]: best = (sse, ft, s)
    _, ft0, s0 = best
    obj = lambda z: solve_linear(kind, data, z[0], np.exp(z[1]))[0]
    o = minimize(obj, [ft0, np.log(s0)], method='Nelder-Mead', options=dict(xatol=0.05, fatol=1e-6, maxiter=400))
    ft, s = o.x[0], float(np.exp(o.x[1]))
    sse, W0, b1, a0 = solve_linear(kind, data, ft, s)
    return dict(kind=kind, ft=float(ft), s=s, a0=a0, W0=W0, b1=b1, sse=sse, npts=sum(len(f) for f, _ in data), k=2*len(data)+3)


def W_of(kind, p, f, W0, b1):
    g, x2 = basis(kind, f, p['ft'], p['s']); return W0 + b1*g + p['a0']*x2


def grids(kind, data):
    fall = np.concatenate([f for f, _ in data])
    ftg = np.arange(np.quantile(fall, .2)//5*5, np.quantile(fall, .85), 10.)
    sg = np.exp(np.linspace(np.log(2e-4 if kind == 'hinge' else 2e-7), np.log(3e-2 if kind == 'hinge' else 3e-5), 28))
    return ftg, sg


def aicc(sse, n, k):
    k = k+1  # noise variance
    return n*np.log(sse/n)+2*k+2*k*(k+1)/(n-k-1)
