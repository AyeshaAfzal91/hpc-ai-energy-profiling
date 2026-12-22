"""v45 figures: method comparison as a forest plot (replaces the former method table), transition frequency per GPU
(replaces the parameter table), voltage test on four GPUs, power-model comparison folded into the forest plot.
Inputs: methods_forest.csv (forest_data.py), voltage_all_*.{json,csv} (voltage_all.py), fits.csv, numbers_ext.json.
Usage: python figs_v45.py <outdir>"""
import sys, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches
from matplotlib.lines import Line2D
OUT = sys.argv[1] if len(sys.argv) > 1 else 'figs_out'; os.makedirs(OUT, exist_ok=True)
A = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'TeX Gyre Termes', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.5,
 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
 'grid.color': '#e6e6e6', 'grid.linewidth': 0.4, 'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
 'savefig.pad_inches': 0.02, 'axes.edgecolor': '#666666', 'text.color': '#191919', 'axes.labelcolor': '#191919', 'legend.frameon': False})
G = ['A40', 'A100', 'H100', 'H200', 'B300', 'MI300X']
COL = dict(zip(G, ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#b5179e'])); MK = dict(zip(G, ['o', 's', '^', 'D', 'P', 'v']))
DARK = {'A40': '#1a5fae', 'A100': '#c4520f', 'H100': '#00785f', 'H200': '#9c6b00'}      # text shades with 4.5:1 on white
GRAY = '#666666'; INK = '#191919'
FIGS = []

# ---------------------------------------------------------------- (1) forest plot of clock-selection methods
X = pd.read_csv(f'{A}/methods_forest.csv')
keep = [('Default (highest clock)', 'in-sample'), ('CPU formula [3]', 'in-sample'), ('Transition frequency', 'in-sample'),
        ('Compute-bound form', 'in-sample'), ('Full model', 'in-sample'),
        ('Segment power model [3]', 'held-out'), ('Compute-bound form', 'held-out'), ('Full model', 'held-out'),
        ('Full model, hierarchical', 'held-out'),
        ('Two-point', 'LOWO, NVIDIA'), ('Two-point, curvature from voltage', 'LOWO, NVIDIA'),
        ('Per-GPU clock table', 'LOWO, NVIDIA'), ('Table + two-point check', 'LOWO, NVIDIA')]
X = pd.concat([X[(X.method == m) & (X.protocol == p)] for m, p in keep]).reset_index(drop=True)
LAB = {'Default (highest clock)': 'highest clock (default)', 'CPU formula [3]': r'CPU formula $\sqrt{W_0/a_2}$',
       'Transition frequency': r'transition frequency $f_t$', 'Compute-bound form': 'compute-bound form, Eq. 6',
       'Full model': 'full model, Eq. 5', 'Segment power model [3]': 'piece-wise power model',
       'Full model, hierarchical': 'full model, joint fit per GPU', 'Two-point': 'two-point predictor (2 runs)',
       'Two-point, curvature from voltage': 'two-point, voltage curvature (2 runs)', 'Per-GPU clock table': 'per-GPU clock table (no run)',
       'Table + two-point check': 'table + two-point check (2 runs)'}
GRP = {'in-sample': ('in-sample: fit to the whole target sweep (79)', '#7f7f7f'),
       'held-out': (r'held-out: points within $\pm$20% of the optimum withheld (66)', '#1f4e79'),
       'LOWO, NVIDIA': ('no target sweep: calibrated on other workloads (68, NVIDIA)', '#c0504d')}
fig, ax = plt.subplots(figsize=(3.05, 2.5))
y = 0; yt, yl = [], []; heads = []
for gname in ['in-sample', 'held-out', 'LOWO, NVIDIA']:
    heads.append((y, GRP[gname][0], GRP[gname][1])); y += 1
    for _, r in X[X.protocol == gname].iterrows():
        c = GRP[gname][1]; focal = r.method.startswith('Full model') or r.method.startswith('Per-GPU') or r.method.startswith('Table')
        if not np.isnan(r.lo): ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.6 if focal else 1.0, solid_capstyle='butt', zorder=2)
        ax.plot(r['mean'], y, 'o', ms=4.6 if focal else 3.6, color=c, mec='white', mew=0.5, zorder=3)
        ax.plot(r.med, y, 'D', ms=3.0, mfc='white', mec=c, mew=0.7, zorder=3)
        ax.plot(r['max'], y, '|', ms=4.5, color=c, mew=0.8, zorder=3)
        ax.text(260, y, f"{r['mean']:.2f}" if r['mean'] < 10 else f"{r['mean']:.1f}", va='center', ha='right', fontsize=7, color=INK)
        ax.text(600, y, '' if np.isnan(r.err) else f"{r.err:.0f}", va='center', ha='right', fontsize=7, color=INK)
        yt.append(y); yl.append(LAB[r.method]); y += 1
    y += 0.35
ax.axvspan(0.08, 1.0, color='#f0f0f0', zorder=0, lw=0)
ax.text(0.28, -1.35, 'below run-to-run noise', ha='center', va='center', fontsize=6.5, color=GRAY)
for yh, t, c in heads: ax.text(0.085, yh, t, ha='left', va='center', fontsize=7, color=c, style='italic')
ax.text(260, -0.95, 'mean\n[%]', ha='right', va='center', fontsize=6.5, color=GRAY); ax.text(600, -0.95, 'clock\nerror\n[MHz]', ha='right', va='center', fontsize=6.5, color=GRAY)
ax.set_xscale('log'); ax.set_xlim(0.08, 140); ax.set_ylim(y-0.5, -1.9)
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10', '30', '100'])
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.tick_params(axis='y', length=0)
ax.grid(axis='y', visible=False); ax.set_xlabel('energy overhead vs. measured optimum [%], log scale (lower is better)')
ax.legend(handles=[Line2D([], [], color=GRAY, marker='o', ms=4, lw=1.2, label='mean, 95% CI'),
                   Line2D([], [], color=GRAY, marker='D', ms=3, mfc='white', lw=0, label='median'),
                   Line2D([], [], color=GRAY, marker='|', ms=5, lw=0, label='maximum')],
          loc='lower right', bbox_to_anchor=(1.0, 0.0), fontsize=7, handlelength=1.3, borderaxespad=0.1)
ax.spines['left'].set_visible(False)
fig.savefig(f'{OUT}/fig_methods.pdf'); FIGS.append((fig, 'fig_methods', 4.6));

# ---------------------------------------------------------------- (2) transition frequency per GPU
FITS = pd.read_csv(f'{A}/fits.csv'); NE = json.load(open(f'{A}/numbers_ext.json')); V = json.load(open(f'{A}/voltage_all_numbers.json'))
fig, ax = plt.subplots(figsize=(1.85, 1.75))
GG = ['A40', 'A100', 'H100', 'H200', 'MI300X']
rng = np.random.default_rng(3)
for i, g in enumerate(GG):
    s = FITS[(FITS.gpu == g) & (FITS.code != 'FIRESTARTER')]
    ax.scatter(i+0.16*rng.uniform(-1, 1, len(s))-0.12, s.ft, s=7, marker=MK[g], color=COL[g], alpha=0.55, lw=0, zorder=2)
    lo, hi = NE['shared_ci'][f'hinge|{g}']['ft']; ft = NE['hier'][g]['hinge']['ft']
    ax.plot([i+0.18]*2, [lo, hi], color=INK, lw=1.2, zorder=3); ax.plot(i+0.18, ft, 'o', ms=3.2, color=INK, zorder=4)
ax.plot(1+0.36, V['A100']['ft_voltage_fit'], '*', ms=7, color='#c0504d', mec='white', mew=0.4, zorder=5)
ax.set_xticks(range(len(GG))); ax.set_xticklabels(['A40', 'A100', 'H100', 'H200', 'MI300X'], rotation=35, ha='right')
ax.set_ylabel(r'transition frequency $f_t$ [MHz]'); ax.set_xlim(-0.6, len(GG)-0.4); ax.grid(axis='x', visible=False)
ax.legend(handles=[Line2D([], [], color=GRAY, marker='o', ms=3, lw=0, alpha=0.6, label='per sweep'),
                   Line2D([], [], color=INK, marker='o', ms=3, lw=1.2, label='joint fit, 95% CI'),
                   Line2D([], [], color='#c0504d', marker='*', ms=6, lw=0, label='from voltage only')],
          loc='upper left', fontsize=6, handlelength=1.1, borderaxespad=0.0, labelspacing=0.25)
ax.set_ylim(700, 1800)
fig.savefig(f'{OUT}/fig_ft.pdf'); FIGS.append((fig, 'fig_ft', 1.85))

# ---------------------------------------------------------------- (3) (V/Vmin)^2 against clock on four GPUs
CV = pd.read_csv(f'{A}/voltage_all_curve.csv'); CV = CV[(CV.n >= 5) & (CV.f > 450)]   # floor (<= 450 MHz) defines Vmin, so (V/Vmin)^2 = 1 there
fig, ax = plt.subplots(figsize=(1.85, 1.75))
for g in ['A40', 'A100', 'H100', 'H200']:
    c = CV[CV.gpu == g]; h = NE['hier'][g]['hinge']
    ax.scatter(c.f, c.phiV, s=np.clip(4+2*np.log10(c.n), 4, 14), marker=MK[g], color=COL[g], lw=0.3, edgecolor='white', zorder=3)
    ff = np.linspace(500, V[g]['fmax'], 200); ax.plot(ff, 1+h['s']*np.clip(ff-h['ft'], 0, None)**2/ff, color=COL[g], lw=0.9, zorder=2)
SV = json.load(open(f'{A}/stream_voltage.json'))      # STREAM Triad, loaded samples at f_max (v63)
for g in ['A40', 'A100', 'H100', 'H200']:
    ax.scatter([V[g]['fmax']], [SV[g]['phiV_fmax']], s=22, marker=MK[g], facecolor='white', edgecolor=COL[g], linewidth=0.9, zorder=5)
ax.axhline(1, color=GRAY, lw=0.6, ls=':'); ax.text(1980, 0.95, r'floor $V_{\min}$', ha='right', va='top', fontsize=6, color=GRAY)
ax.set_xlabel('SM clock [MHz]'); ax.set_ylabel(r'$(V/V_{\min})^2$'); ax.set_xlim(500, 2080); ax.set_ylim(0.8, 2.45)
ax.legend(handles=[Line2D([], [], color=COL[g], marker=MK[g], ms=3, lw=0.9, label=g) for g in ['A40', 'A100', 'H100', 'H200']]+[Line2D([], [], color=GRAY, marker='o', ms=3.5, mfc='white', lw=0, label='STREAM')],
          loc='upper left', fontsize=6, handlelength=1.2, borderaxespad=0.0, labelspacing=0.2, frameon=False)
fig.savefig(f'{OUT}/fig_volt_curve.pdf'); FIGS.append((fig, 'fig_volt_curve', 1.85))

# ---------------------------------------------------------------- (4) measured vs predicted dynamic-power factor at f_max
fig, ax = plt.subplots(figsize=(1.85, 1.75))
for g in ['A40', 'A100', 'H100', 'H200']:
    v = V[g]
    ax.plot([v['phiM_lo'], v['phiM_hi']], [v['phiV_mean']]*2, color=COL[g], lw=0.8, alpha=0.7, zorder=2)
    ax.plot(v['phiM_med'], v['phiV_mean'], marker=MK[g], ms=3.4, mfc='white', mec=COL[g], mew=0.8, lw=0, zorder=3)
    for p in v['phiV']: ax.plot(v['phiK'], p, marker=MK[g], ms=4, color=COL[g], mec='white', mew=0.4, lw=0, zorder=4)
    ax.plot(v['phiK'], json.load(open(f'{A}/stream_voltage.json'))[g]['phiV_fmax'], marker='x', ms=4.5, color=COL[g], mew=1.0, lw=0, zorder=5)
xx = np.array([1.3, 5.8]); ax.plot(xx, xx, color=INK, lw=0.7); ax.fill_between(xx, xx/1.25, xx*1.25, color='#eeeeee', zorder=0, lw=0)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1.4, 5.8); ax.set_ylim(1.4, 3.2)
ax.set_xticks([1.5, 2, 3, 4, 5]); ax.set_xticklabels(['1.5', '2', '3', '4', '5']); ax.set_yticks([1.5, 2, 2.5, 3]); ax.set_yticklabels(['1.5', '2', '2.5', '3'])
ax.minorticks_off()
ax.set_xlabel(r'model factor at $f_{\max}$'); ax.set_ylabel(r'measured $(V/V_{\min})^2$ at $f_{\max}$')
ax.legend(handles=[Line2D([], [], color=GRAY, marker='o', ms=3.5, lw=0, label=r'activity part $\kappa$'),
                   Line2D([], [], color=GRAY, marker='o', ms=3, mfc='white', lw=0.8, label=r'per sweep $a_2/b_1$'),
                   Line2D([], [], color=GRAY, marker='x', ms=4, mew=1.0, lw=0, label='STREAM')],
          loc='lower right', fontsize=6, handlelength=1.2, borderaxespad=0.0, labelspacing=0.2, frameon=False)
ax.add_artist(ax.get_legend())
ax.legend(handles=[Line2D([], [], color=COL[g], marker=MK[g], ms=2.6, lw=0, label=g) for g in ['A40', 'A100', 'H100', 'H200']]+[Line2D([], [], color=INK, lw=0.7, label='equality'), matplotlib.patches.Patch(color='#eeeeee', label=r'$\pm25\%$')],
          loc='upper left', fontsize=6, handlelength=1.2, borderaxespad=0.0, labelspacing=0.15, frameon=False)
fig.savefig(f'{OUT}/fig_volt_pred.pdf'); FIGS.append((fig, 'fig_volt_pred', 1.85))

# optional render check with the plugin's figure helpers (no effect when they are absent)
try:
    exec(open(os.environ['CS_PLUGINS']+'/claude-science/skills/sci-core-figure-style/kernel.py', 'rb').read())
    for fig, name, w in FIGS:
        fig.savefig(f'{OUT}/{name}_chk.png', dpi=300); print(name, check_figure(fig, f'{OUT}/{name}_chk.png', final_width_in=w, min_pt=6, pictures=False))
except Exception as e:
    print('render check skipped:', type(e).__name__)
for fig, name, w in FIGS: plt.close(fig)
