import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from common import *
PARAMS = dict(BASE); DOMAIN = lambda p: (100, 20000)
CONSTRAINT = lambda p: 2*p["a2"]*p["ft"] > p["b1"]
OBJECTIVE = lambda f, p: W(f, p)/f**2
CLOSED_FORMS = {"f_EDP (Thm 1)": lambda p: 2*(p["W0"] + p["a2"]*p["ft"]**2)/(2*p["a2"]*p["ft"] - p["b1"])}
