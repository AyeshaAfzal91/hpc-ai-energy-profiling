"""Schematic of the performance model and the optimality condition (Fig. 2), same illustrative parameters as Fig. 1."""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, A); from subcap import save_panels_fixed
plt.rcParams.update({'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight',
                     'savefig.pad_inches':0.02,'axes.titlesize':7,'axes.titlelocation':'left'})
C_CB, C_MB, C_FLOOR, C_RISE = '#1f5fbf', '#b5179e', '#e8f0fb', '#fdf0e1'
W0, b1, ft, a2 = 70.0, 0.10, 1000.0, 2e-4
fs, fB = 350.0, 200.0
fmin, fmax = 60.0, 2000.0
f = np.linspace(fmin, fmax, 4000)
W = W0 + b1*f + a2*np.clip(f-ft, 0, None)**2
eW = f*(b1 + 2*a2*np.clip(f-ft, 0, None))/W
c, m = fs, 1.0
tc = c/f; tm = m*np.maximum(1, fB/f); tau = tc + tm
eP_mem = np.where(f < fB, 1.0, fs/(f+fs))
def cross(y):
    d = eW - y; i = np.where(np.diff(np.sign(d)) > 0)[0]; return f[i[0]] if len(i) else np.nan
fcb0 = cross(np.ones_like(f)); fcb1 = cross(2*np.ones_like(f))
fm0 = cross(eP_mem); fm1 = cross(2*eP_mem)
Lam = W0*fs/(b1*ft**2)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 4.3), gridspec_kw=dict(hspace=0.75, height_ratios=[1.1, 1.35]))
# (a) time per unit of work: the regimes of Table III
K, H = 1050.0, 1.5                      # host-bound iteration: kernel work K, host time H, saturation clock K/H
tau_h = np.maximum(K/f, H)
x = 0.10; taumax = c/fmax + m; fx = c/((1+x)*taumax - m)
ax1.axvspan(0, ft, color=C_FLOOR, zorder=0); ax1.axvspan(ft, fmax, color=C_RISE, zorder=0)
# throughput P = 1/tau, each curve normalised to its value at f_max
P_m = 1/tau; P_m /= P_m[-1]; ceil = tau[-1]/m            # memory ceiling 1/m in the same units
P_c = f/fmax; P_h = np.minimum(f*H/K, 1.0)
ax1.plot(f, P_m, color='k', lw=1.5, label='memory-sensitive')
ax1.plot(f, P_c, color=C_CB, lw=1.1, ls='--', label='compute-bound ($m=0$)')
ax1.plot(f, P_h, color='0.55', lw=1.1, label='host-bound')
ax1.axhline(ceil, color=C_MB, lw=1.0, ls=':', label='memory ceiling $1/m$')
ax1.hlines(1/(1+x), fx, fmax, color='#c0392b', lw=0.9, ls='--', label='slowdown limit $x=10\\%$')
ax1.plot([fx], [1/(1+x)], 'o', color='#c0392b', ms=3.5, zorder=5); ax1.text(fx, 1/(1+x)-0.17, '$f_x$', color='#c0392b', fontsize=7, ha='center')
ax1.plot([K/H], [1.0], 'o', color='0.4', ms=3.5, zorder=5); ax1.text(K/H-30, 1.07, '$K/H$', color='0.35', fontsize=7, ha='center')
ax1.plot([fs], [0.5*ceil], 'o', color=C_MB, ms=3.5, zorder=5); ax1.text(fs+40, 0.5*ceil-0.13, 'half ceiling', color=C_MB, fontsize=6.5, ha='left')
_ym = 1.3/1.95
for xx in (fs, fB, ft):
    ax1.axvline(xx, color='0.4', lw=0.6, ls='-.' if xx != ft else ':', ymax=_ym)
ax1.set_ylim(0, 1.95); ax1.set_xlim(0, fmax); ax1.set_yticks([0, 1])
ax1.set_ylabel('throughput $P/P(f_{\\max})$'); ax1.set_xlabel('core clock $f$')
ax1.set_xticks([fmin, fB, fs, ft, fmax]); ax1.set_xticklabels(['$f_{\\min}$', '$f_B$', '$f_s$', '$f_t$', '$f_{\\max}$'])
ax1.legend(frameon=False, loc='upper left', ncol=2, fontsize=6.5, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25, columnspacing=0.8)
ax1.set_title('(a) performance model')
# (b) elasticities for n = 0 (energy) and n = 1 (EDP)
ax2.axvspan(0, ft, color=C_FLOOR, zorder=0); ax2.axvspan(ft, fmax, color=C_RISE, zorder=0)
ax2.plot(f, eW, color='k', lw=1.5, label='$\\varepsilon_W$')
ax2.plot(f, np.ones_like(f), color=C_CB, lw=1.1, ls='--', label='$(n{+}1)\\varepsilon_P$, compute-bound')
ax2.plot(f, 2*np.ones_like(f), color=C_CB, lw=1.1, ls='--')
ax2.plot(f, eP_mem, color=C_MB, lw=1.1, ls=':', label='$(n{+}1)\\varepsilon_P$, memory-sensitive')
ax2.plot(f, 2*eP_mem, color=C_MB, lw=1.1, ls=':')
ax2.text(fmax-15, 1.05, '$n=0$', fontsize=6.5, color='0.3', ha='right'); ax2.text(fmax-15, 2.25, '$n=1$', fontsize=6.5, color='0.3', ha='right')
pts = [(fcb0, 1, C_CB, '$f_{cb}=f^{(0)}_{cb}=f^*_E$', (140, -0.3), 'left'),
       (fcb1, 2, C_CB, '$f^{(1)}_{cb}=f^*_{\\rm EDP}$', (-120, 0.35), 'right'),
       (fm0, np.interp(fm0, f, eP_mem), C_MB, '$f_{\\rm mem}=f^{(0)}_{\\rm mem}$', (60, -0.3), 'left'),
       (fm1, np.interp(fm1, f, 2*eP_mem), C_MB, '$f^{(1)}_{\\rm mem}$', (-200, 0.75), 'center')]
for x, y, col, lab, (dx, dy), ha in pts:
    ax2.plot([x], [y], 'o', color=col, ms=4.5, zorder=5)
    ax2.annotate(lab, (x, y), xytext=(x+dx, y+dy), fontsize=6.5, color=col, ha=ha, arrowprops=dict(arrowstyle='-', lw=0.5, color=col))
_ym = 2.2/3.55
ax2.axvline(ft, color='0.35', lw=0.8, ls=':', ymax=_ym); ax2.axvline(fB, color='0.4', lw=0.7, ls='-.', ymax=_ym); ax2.axvline(fs, color='0.4', lw=0.7, ls='-.', ymax=_ym)
ax2.text(fmax-30, 3.45, '$\\Lambda=(f_{\\rm mem}/f_t)^2<1$:\n$f_{\\rm mem}<f_t$', fontsize=6.5, color=C_MB, ha='right', va='top')
ax2.set_xlim(0, fmax); ax2.set_ylim(0, 3.55); ax2.set_yticks([0, 1, 2])
ax2.set_xticks([fmin, fB, fs, ft, fmax]); ax2.set_xticklabels(['$f_{\\min}$', '$f_B$', '$f_s$', '$f_t$', '$f_{\\max}$'])
ax2.set_xlabel('core clock $f$'); ax2.set_ylabel('elasticity')
ax2.legend(frameon=False, loc='upper left', ncol=1, fontsize=6.5, handlelength=1.8, borderaxespad=0.2)
ax2.set_title('(b) optimality condition $\\varepsilon_W=(n+1)\\,\\varepsilon_P$')
fig.savefig('/tmp/fig_theory_chk.png', dpi=250); print(save_panels_fixed(fig, A+'/figs_out/fig_theory')); plt.close(fig)
print('fx', round(fx), 'K/H', K/H, 'fcb0', round(fcb0), 'fcb1', round(fcb1), 'fm0', round(fm0), 'fm1', round(fm1), 'Lam', Lam,
      'fedp_cf', 2*(W0+a2*ft**2)/(2*a2*ft-b1), 'fcb_cf', ft*np.sqrt(1+W0/(a2*ft**2)), 'fmem_cf', np.sqrt(W0*fs/b1))
