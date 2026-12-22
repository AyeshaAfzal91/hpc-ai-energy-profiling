import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from subcap import bottom_subcaptions
"""Phase-resolved job optimum (theory illustration, H200-like constants): a compute-bound prefill phase and a
host-bound decode phase share one locked clock. Writes numbers_phase.json and figs/fig9.pdf."""
import sys, json; sys.path.insert(0, '/home/claude/analysis_u')
import numpy as np, pandas as pd
exec(open('/home/claude/analysis_u/figs.py').read().split('OUT=')[0])  # styles, palette
from ppam_data import TAB2
R = pd.read_csv('/home/claude/analysis_u/results.csv'); O = json.load(open('/home/claude/analysis_u/numbers.json'))
m = R[(R.code != 'FIRESTARTER') & (R.gpu == 'H200')]
W0 = float(m.W0.median()); ft = O['gpu']['H200']['ft_med']; kap = O['gpu']['H200']['ratio_med']
b1p = float(m.b1.median())                                 # prefill: activity of the median H200 MD code
fdef = 1830.                                               # delivered default clock on H200
Wdec = np.median([v[1] for c in TAB2.values() for a, v in c.items() if a != 'GDN'])   # decode power at fdef [5]
b1d = (Wdec-W0)/(fdef+kap*(fdef-ft)**2)                    # decode activity that reproduces that power
fB = 780.                                                  # decode throughput threshold (median optimum in [5])
Wf = lambda f, b1: W0+b1*f+kap*b1*np.clip(f-ft, 0, None)**2
g = np.linspace(390, 1980, 15901)
def job(s):
    """s = prefill share of job energy at f_def. Returns single-clock optimum and per-phase optima."""
    Ep = lambda f: Wf(f, b1p)*(fdef/f)                     # prefill time scales as 1/f (normalised to 1 at f_def)
    Ed = lambda f: Wf(f, b1d)*np.maximum(fB/f, 1.0)*(fdef/fB)/ (fdef/fB)   # decode time max(K/f, H), normalised at f_def
    wp = s/Ep(fdef); wd = (1-s)/Ed(fdef)
    E = wp*Ep(g)+wd*Ed(g); i = np.argmin(E)
    fp = g[np.argmin(Ep(g))]; fd = g[np.argmin(Ed(g))]
    pen = lambda f: float((wp*Ep(f)+wd*Ed(f))/E[i]-1)
    return float(g[i]), float(fp), float(fd), pen(fp), pen(fd), pen(fdef)
S_ = np.linspace(0, 1, 101); res = np.array([job(s) for s in S_])
out = dict(W0=W0, ft=ft, kappa=kap, b1_prefill=b1p, b1_decode=b1d, W_decode_fdef=float(Wdec), fB=fB,
           f_prefill=float(res[0, 1]), f_decode=float(res[0, 2]),
           at={str(s): dict(f_job=float(job(s)[0]), pen_prefill_clock=job(s)[3], pen_decode_clock=job(s)[4], pen_default=job(s)[5]) for s in (0.2, 0.5, 0.8)})
json.dump(out, open('/home/claude/analysis_u/numbers_phase.json', 'w'), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(wspace=0.55))
a = ax[0]
a.plot(S_, res[:, 0], color=INK, lw=1.2, label='job optimum')
a.axhline(res[0, 1], color=GRAY, lw=0.7, ls='--'); a.axhline(fB, color=GRAY, lw=0.7, ls=':')
a.text(0.02, res[0, 1]+25, 'prefill alone', fontsize=7, color=GRAY); a.text(0.98, fB-25, 'decode alone', fontsize=7, color=GRAY, ha='right', va='top')
a.set_xlabel('prefill share of energy'); a.set_ylabel('optimal clock [MHz]'); a.set_ylim(600, 1500); a.set_title('(a) one clock, two phases', fontsize=7.5)
a = ax[1]
a.plot(S_, 100*res[:, 3], color=INK, lw=1.1, ls='--', label='prefill clock')
a.plot(S_, 100*res[:, 4], color=INK, lw=1.1, ls=':', label='decode clock')
a.plot(S_, 100*res[:, 5], color='#6a4ce2', lw=1.1, label='default')
a.set_xlabel('prefill share of energy'); a.set_ylabel('energy overhead [%]'); a.set_ylim(0, None)
a.legend(frameon=False, loc='upper center', borderaxespad=0.1, handlelength=1.6); a.set_title('(b) cost of other clocks', fontsize=7.5)
bottom_subcaptions(fig); fig.savefig('/home/claude/analysis_u/figs_out/fig9.pdf'); plt.close(fig)
print(json.dumps(out, indent=1))
