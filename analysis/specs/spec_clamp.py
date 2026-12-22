import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from common import *
PARAMS = dict(BASE, fs=(50, 20000, "log"), fB=(50, 2500, "lin")); DOMAIN = lambda p: (20, 5000)
OBJECTIVE = lambda f, p: W(f, p)*(p["fs"]/f + np.maximum(1, p["fB"]/f))
CLOSED_FORMS = {"clamp (Thm 3)": lambda p: min(fcb(p), max(p["fB"], fmem(p)))}
