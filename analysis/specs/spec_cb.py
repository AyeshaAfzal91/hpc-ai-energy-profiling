import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from common import *
PARAMS = dict(BASE); DOMAIN = lambda p: (100, 4000)
OBJECTIVE = lambda f, p: W(f, p)/f
CLOSED_FORMS = {"f_cb (Thm 1)": fcb}
