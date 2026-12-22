"""Conceptual schematic of the power model and the compute-bound optima (Fig. 1).
Drawn from Eqs. (1), (7), (8) with illustrative parameters; not fitted to any sweep."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs_out', 'fig_schematic.pdf')
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left'})
W0, b1, ft, a2 = 70.0, 0.10, 1000.0, 2.0e-4          # illustrative (2 a2 ft > b1: interior EDP optimum)
fs, Wcap = 350.0, 255.0
f = np.linspace(1, 2000, 2000)
W = W0 + b1*f + a2*np.clip(f-ft, 0, None)**2
Pi = W0/(a2*ft**2); fcb = ft*np.sqrt(1+Pi); fedp = 2*(W0+a2*ft**2)/(2*a2*ft-b1)
Lam = W0*fs/(b1*ft**2); fmem = ft*np.sqrt(Lam)
Wcb = W0+b1*fcb+a2*(fcb-ft)**2; Wm = W0+b1*fmem
fe = f[f >= 200]; We = W[f >= 200]
Ec = We/fe; Ec /= Ec.min(); Ed = We/fe**2; Ed /= Ed.min(); Em = We*(1/fe+1/fs); Em /= Em.min()
for _e in (Ec, Ed, Em): _e[_e > 1.6] = np.nan   # keep a free band at the top for the legend
C_FLOOR, C_RISE = '#e8f0fb', '#fdf0e1'
C_CB, C_MB, C_CAP, C_EDP = '#1f5fbf', '#b5179e', '#c0392b', '#2e8b57'

def draw():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 3.9), gridspec_kw=dict(hspace=0.6))
    for ax in (ax1, ax2):
        ax.axvspan(0, ft, color=C_FLOOR, zorder=0); ax.axvspan(ft, 2000, color=C_RISE, zorder=0)
        ax.axvline(ft, color='0.35', lw=0.8, ls=':', zorder=1, ymax=(0.6 if ax is ax2 else 1))
        ax.set_xlim(0, 2000)
    # (a) power model and its parameters
    ax1.plot(f, W, color='k', lw=1.6, zorder=3)
    ax1.plot(f[f > ft], W0+b1*f[f > ft], color='0.45', lw=0.9, ls='--', zorder=2)
    ax1.plot([0], [W0], 'o', color='k', ms=4, zorder=5, clip_on=False)
    ax1.annotate('$W_0$', (0, W0), xytext=(60, W0-28), fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=0.6))
    x0, x1 = 300, 650; ax1.plot([x0, x1, x1], [W0+b1*x0, W0+b1*x0, W0+b1*x1], color='#2b4c7e', lw=0.8, zorder=4)
    ax1.text(x1+20, W0+b1*(x0+x1)/2-8, 'slope $b_1$', fontsize=7, color='#2b4c7e', va='center')
    xa = 1750; ax1.annotate('', (xa, W0+b1*xa), (xa, W0+b1*xa+a2*(xa-ft)**2), arrowprops=dict(arrowstyle='<->', lw=0.7, color='#8a5a12'))
    ax1.annotate('$a_2(f-f_t)^2$\n$a_2=a_0+\\kappa b_1$', (xa, W0+b1*xa+0.5*a2*(xa-ft)**2), xytext=(1480, 130), fontsize=7, color='#8a5a12', ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color='#8a5a12'))
    ax1.text(ft/2, 465, 'voltage floor: $V=V_{\\min}$', ha='center', va='top', fontsize=7, color='#2b4c7e')
    ax1.text((ft+2000)/2, 465, 'voltage rises', ha='center', va='top', fontsize=7, color='#8a5a12')
    ax1.axhline(Wcap, color=C_CAP, lw=1.0, ls='--', zorder=2)
    ax1.text(40, Wcap+6, 'lowest cap', color=C_CAP, ha='left', va='bottom', fontsize=7)
    ax1.plot([0, 1.25*fcb], [0, 1.25*Wcb], color=C_CB, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax1.plot([fcb], [Wcb], 'o', color=C_CB, ms=5, zorder=5); ax1.plot([fmem], [Wm], 'o', color=C_MB, ms=5, zorder=5)
    ax1.text(fcb, Wcb-30, '$W^*$', color=C_CB, fontsize=7, ha='center', va='top'); ax1.text(fmem, Wm+10, '$W^*$', color=C_MB, ha='center', va='bottom', fontsize=7)
    ax1.set_ylabel('board power $W$'); ax1.set_ylim(0, 480); ax1.set_yticks([])
    ax1.set_xticks([0, ft, 2000]); ax1.set_xticklabels(['0', '$f_t$', '$f_{\\max}$']); ax1.set_xlabel('core clock $f$')
    ax1.set_title('(a) power: $W_0$, $b_1$, $a_2$, voltage floor and lowest cap')
    # (b) energy and EDP
    ax2.plot(fe, Ec, color=C_CB, lw=1.6, zorder=3, label='energy, compute-bound ($m=0$)')
    ax2.plot(fe, Em, color=C_MB, lw=1.5, ls='--', zorder=3, label='energy, memory-sensitive ($\\Lambda<1$)')
    ax2.plot(fe, Ed, color=C_EDP, lw=1.3, ls='-.', zorder=3, label='EDP, compute-bound')
    ax2.plot([fcb], [1], 'o', color=C_CB, ms=5, zorder=4); ax2.plot([fedp], [1], 's', color=C_EDP, ms=4.5, zorder=4)
    ax2.plot([fmem], [1], 'o', color=C_MB, ms=5, zorder=4)
    ax2.annotate('$f^*_E=f_t\\sqrt{1+\\Pi}$', (fcb, 1), xytext=(fcb-60, 0.83), fontsize=7, color=C_CB, ha='center', arrowprops=dict(arrowstyle='-', lw=0.6, color=C_CB))
    ax2.annotate('$f^*_{\\rm EDP}$', (fedp, 1), xytext=(fedp, 0.83), fontsize=7, color=C_EDP, ha='center', arrowprops=dict(arrowstyle='-', lw=0.6, color=C_EDP))
    ax2.annotate('$f^*_E=f_t\\sqrt{\\Lambda}$', (fmem, 1), xytext=(fmem-60, 0.83), fontsize=7, color=C_MB, ha='center', arrowprops=dict(arrowstyle='-', lw=0.6, color=C_MB))
    ax2.set_ylim(0.75, 2.2); ax2.set_yticks([1]); ax2.set_ylabel('metric / minimum')
    ax2.set_xticks([0, ft, 2000]); ax2.set_xticklabels(['0', '$f_t$', '$f_{\\max}$']); ax2.set_xlabel('core clock $f$')
    ax2.legend(frameon=False, loc='upper center', ncol=1, fontsize=6.5, handlelength=1.8, borderaxespad=0.2)
    ax2.set_title('(b) energy and EDP optima')
    return fig

if __name__ == '__main__':
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from subcap import save_panels_fixed
    fig = draw(); fig.savefig('/tmp/schem_chk.png', dpi=250); print(save_panels_fixed(fig, OUT[:-4])); plt.close(fig)
    print('Pi %.2f fcb %.0f fedp %.0f Lam %.2f fmem %.0f Wcb %.0f Wm %.0f' % (Pi, fcb, fedp, Lam, fmem, Wcb, Wm))
