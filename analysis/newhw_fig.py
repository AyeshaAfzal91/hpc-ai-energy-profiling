"""Fig. 10 (v7): (a) B300 GROMACS PI_large_test energy and model; (b, c) MI300X measured energy per workload with
per-workload model fits (power from amd-smi logs, throughput from GROMACS logs); (d) cap reachability (Theorem 2(ii)).
Needs step10.py (B300) and step12.py (MI300X) in this folder."""
import os, runpy, numpy as np
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
NS = {}
exec(open(f'{HERE}/figs.py').read().split('OUT=')[0], NS)
exec(open(f'{HERE}/step10.py').read().split("# ----------------------------------------------------------------- MI300X")[0], NS)
M = runpy.run_path(f'{HERE}/step12.py')
plt, W_hinge, tau_model, INK, GRAY = NS['plt'], NS['W_hinge'], NS['tau_model'], NS['INK'], NS['GRAY']
f, E, rm, p, q = NS['f'], NS['E'], NS['rm'], NS['p'], NS['q']
P, D, SW, CA = M['P'], M['D'], M['SW'], M['CA']
COLS = {'eag1': '#0072B2', 'stmv_pme_nvt': '#E69F00', '2md_start0': '#009E73', 'rnanvt': '#CC79A7', 'PI_large_test': '#56B4E9', 'FL_md1_berendsen': INK}
NAME = {'eag1': 'eag1', 'stmv_pme_nvt': 'stmv', '2md_start0': '2md', 'rnanvt': 'rnanvt', 'PI_large_test': 'PI', 'FL_md1_berendsen': 'FL'}


def mi_panel(a, benches, title, ylim):
    for b in benches:
        k, pb, qb = SW[b]; fa = np.array(sorted(P[b]), float); Ea = np.array([D[b][int(c)]/P[b][int(c)] for c in fa]); Emin = Ea.min()
        kept = np.isin(fa, k.setting.values.astype(float))
        a.scatter(fa[kept], Ea[kept]/Emin, s=8, color=COLS[b], edgecolor='white', linewidth=0.3, zorder=3)
        a.scatter(fa[~kept], Ea[~kept]/Emin, s=12, marker='x', color=COLS[b], linewidth=0.6, zorder=3)
        gg = np.linspace(fa.min(), fa.max(), 400)
        a.plot(gg, W_hinge(pb, gg)*tau_model(qb, gg)/Emin, color=COLS[b], lw=0.8, label=NAME[b])
    a.set_ylim(*ylim); a.set_xlabel('$f$ [MHz]'); a.set_ylabel('$E/E^*$'); a.set_title(title, fontsize=8, loc='left')
    a.legend(frameon=False, loc='upper center', ncol=2 if len(benches) > 2 else 1, fontsize=7, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)


fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.5), gridspec_kw=dict(wspace=0.45, hspace=0.62))
a = axs[0, 0]; En = E/E.min(); g = np.linspace(f.min(), f.max(), 400)
a.scatter(f, En, s=10, color='#56B4E9', edgecolor='white', linewidth=0.4, zorder=3)
if len(rm): a.scatter(rm.setting, (rm.power/rm.perf)/E.min(), s=14, marker='x', color=GRAY, linewidth=0.7, zorder=3)
a.plot(g, W_hinge(p, g)*tau_model(q, g)/E.min(), color=INK, lw=0.9, label='model')
a.plot(g, W_hinge(NS['pl_'], g)*tau_model(NS['ql_'], g)/E.min(), color=INK, lw=0.8, ls='--', label='fit $f\\leq0.8f^*$')
a.axvline(NS['fe5'], color='#6a4ce2', lw=0.7, ls=':'); a.text(NS['fe5']+30, 1.12, 'Eq. (5)', fontsize=7, color='#6a4ce2', rotation=90)
a.set_ylim(0.95, 1.75); a.set_xlabel('$f$ [MHz]'); a.set_ylabel('$E/E^*$'); a.set_title('(a) B300', fontsize=8, loc='left')
a.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.05, 1.03), handlelength=1.5, fontsize=7)
mi_panel(axs[0, 1], ['eag1', 'stmv_pme_nvt'], '(b) MI300X, large systems', (0.95, 1.55))
mi_panel(axs[1, 0], ['2md_start0', 'rnanvt', 'PI_large_test', 'FL_md1_berendsen'], '(c) MI300X, small systems', (0.95, 2.05))
a = axs[1, 1]
a.scatter(CA.Wstar/400., CA.ratio, s=16, marker='s', color='#D55E00', edgecolor='white', linewidth=0.4, zorder=3)
a.scatter(NS['Wstar']/NS['capmin'], NS['Ecap'].min()/NS['E'].min(), s=22, marker='o', color='#56B4E9', edgecolor='white', linewidth=0.4, zorder=3)
a.axvline(1, color=GRAY, lw=0.7, ls='--'); a.set_xlim(0.5, 2.15)
a.text(0.96, 1.2, 'unreach-\nable', fontsize=7, color=GRAY, ha='right', va='center'); a.text(1.04, 1.2, 'reachable', fontsize=7, color=GRAY, va='center')
a.legend(handles=[Line2D([], [], marker='s', ls='', ms=4, color='#D55E00', label='MI300X'), Line2D([], [], marker='o', ls='', ms=4, color='#56B4E9', label='B300')],
         frameon=False, loc='upper right', handletextpad=0.1, fontsize=7)
a.set_xlabel('$W(f^*_E)$ / lowest cap'); a.set_ylabel(r'$E^*_{\rm cap}/E^*_{\rm clock}$'); a.set_ylim(0.95, 1.4); a.set_title('(d) cap reachability', fontsize=8, loc='left')
fig.savefig(os.path.join(HERE, '..', 'figs', 'fig10.pdf')); plt.close(fig)
