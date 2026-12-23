import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from common import *
PARAMS = dict(BASE, fs=(50, 20000, "log")); DOMAIN = lambda p: (20, 5000)
OBJECTIVE = lambda f, p: W(f, p)*(p["fs"]/f + 1)        # m = 1, c = fs
CLOSED_FORMS = {"f_mem / cubic (Thm 2)": fmem}
