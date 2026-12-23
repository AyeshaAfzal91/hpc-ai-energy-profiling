"""A40 core voltage (Fig. voltage). Data: voltage_numbers.json, voltage_curve.csv, voltage_phi_points.csv (from voltage_a40.py)."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, A); from subcap import save_panels
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
                     'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.titlesize':7.5,'axes.titlelocation':'left'})
N = json.load(open(A+'/voltage_numbers.json')); cur = pd.read_csv(A+'/voltage_curve.csv'); K = pd.read_csv(A+'/voltage_phi_points.csv')
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(wspace=0.5))
a = ax[0]
a.plot(cur.f, cur['median'], 'o', ms=2.5, color='#1f4e79')
a.plot([1095, 1110], [0.713, 0.706], 's', ms=3, color='#1f4e79', mfc='white')
a.axhline(N['Vmin'], color='0.5', lw=0.7, ls=':'); a.axvline(1141, color='0.5', lw=0.7, ls='--')
a.text(1160, 0.95, '$f_t$', fontsize=7, color='0.4'); a.text(1250, N['Vmin']+0.012, '$V_{\\min}$', fontsize=7, color='0.4')
a.set_xlabel('SM clock [MHz]'); a.set_ylabel('core voltage [V]'); a.set_xlim(1050, 1780); a.set_ylim(0.66, 1.04)
a.set_title('(a) core voltage')
b = ax[1]; f = np.linspace(1420, 1760, 100)
b.plot(f, 1+3.6e-3*(f-1141)**2/f, color='#c0504d', lw=1, label='$\\kappa$ part')
b.plot(K.f, K.phiM, '^', ms=2, color='0.6', label='$a_2/b_1$ per code')
b.plot(K.f, K.phiV, 'o', ms=2.5, color='#1f4e79', label='$(V/V_{\\min})^2$')
b.set_xlabel('SM clock [MHz]'); b.set_ylabel('dyn. power factor'); b.set_xlim(1420, 1760); b.set_ylim(1.0, 2.7)
b.legend(frameon=False, loc='upper left', handlelength=1); b.set_title('(b) dynamic-power factor')
save_panels(fig, A+'/figs_out/fig_voltage'); plt.close(fig)
