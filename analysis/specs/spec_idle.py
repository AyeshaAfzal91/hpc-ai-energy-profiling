import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from common import *
PARAMS = dict(BASE, i1=(0.005, 0.06, "lin"), rho=(0.0, 6.0, "lin")); DOMAIN = lambda p: (50, 4000)
# kernel time K/f with K = ft (compute time 1 at f_t), gap H = rho; idle power I0 + i1 f
OBJECTIVE = lambda f, p: W(f, p)*p["ft"]/f + (40 + p["i1"]*f)*p["rho"]
def fid(p):
    G = p["i1"]*p["rho"]*p["ft"]**2/(p["W0"]*p["ft"]); P = p["W0"]/(p["a2"]*p["ft"]**2)
    return p["ft"]*np.sqrt((1 + P)/(1 + G*P)) if G <= 1 else p["ft"]/np.sqrt(G)
CLOSED_FORMS = {"idle gap (Sec III-F)": fid}
