"""Fig. 4b (held-out prediction vs measured optimum, 67 MD sweeps) drawn at its printed size (~1.4 in) so that
its type prints at 6.5-7 pt. Same data and marks as figs.py, Fig. 1 panel (c).  Usage: python fig4b.py <outdir>"""
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_v66_figs.py')).read()
exec(src.split('# ---------- Fig 1')[0])
from matplotlib.lines import Line2D
OUTD = sys.argv[1] if len(sys.argv) > 1 else '.'
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5})
fig, a = plt.subplots(figsize=(1.62, 1.55)); h = M.dropna(subset=['fho'])
hs = []
for g in G:
    s = h[h.gpu == g].merge(CIs, on=['code', 'gpu', 'bench'], how='left')
    if not len(s): continue
    a.errorbar(s.fho, s.fstar, xerr=[np.clip(s.fho-s.fho_lo, 0, None), np.clip(s.fho_hi-s.fho, 0, None)], fmt='none', ecolor=COL[g], elinewidth=0.5, alpha=0.6, zorder=1)
    a.scatter(s.fho, s.fstar, s=10, marker=MK[g], color=COL[g], edgecolor='white', linewidth=0.3, zorder=2)
    hs.append(Line2D([], [], marker=MK[g], ls='', color=COL[g], ms=3.5, label=g))
lim = [950, 1520]; a.plot(lim, lim, color=INK, lw=0.7); a.plot(lim, [lim[0]+75, lim[1]+75], color=GRAY, lw=0.6, ls=':'); a.plot(lim, [lim[0]-75, lim[1]-75], color=GRAY, lw=0.6, ls=':')
a.set_xlim(lim); a.set_ylim(lim); a.set_xticks([1000, 1200, 1400]); a.set_yticks([1000, 1200, 1400])
a.set_xlabel('predicted $f^*_E$ [MHz]'); a.set_ylabel('measured $f^*_E$ [MHz]')
a.legend(handles=hs, frameon=False, loc='upper left', ncol=2, handletextpad=0.05, borderaxespad=0.05, columnspacing=0.3, labelspacing=0.2)
fig.savefig(os.path.join(OUTD, 'fig1_c.pdf')); fig.savefig('/tmp/fig1_c.png', dpi=300)
