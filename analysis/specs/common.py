import numpy as np
BASE = dict(W0=(30, 200, "lin"), b1=(0.03, 0.3, "lin"), a2=(1e-5, 5e-4, "log"), ft=(600, 1400, "lin"))
def W(f, p): return p["W0"] + p["b1"]*f + p["a2"]*np.clip(f - p["ft"], 0, None)**2
def fcb(p): return np.sqrt(p["ft"]**2 + p["W0"]/p["a2"])
def fmem(p):
    fs = p["fs"]; L = p["W0"]/(p["b1"]*p["ft"])*fs/p["ft"]
    if L < 1: return p["ft"]*np.sqrt(L)
    r = np.roots([2*p["a2"], p["b1"] - 2*p["a2"]*p["ft"] + p["a2"]*fs, 0, -(p["W0"] + p["a2"]*p["ft"]**2)*fs])
    r = [x.real for x in r if abs(x.imag) < 1e-9 and x.real > 0]
    return max(r)
