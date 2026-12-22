"""Synthetic limits on the NVIDIA L4: Pi solver (compute-bound, low activity) and BabelStream Triad (memory-bound).
Data: clock and power-cap sweeps of [afzal2025unplugged] (nvidia-smi power logs, 100 ms), dataset folders
Pi-sweep/ and BabelStream-sweep/build/. Clocks were set as application clocks (memory 6251 MHz).
Usage: python synthetic_l4.py <dataset-root> <figdir>
Writes numbers_synthetic.json and <figdir>/fig_l4_synth.pdf."""
import sys, os, re, glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT, FIG = sys.argv[1], sys.argv[2]

def runs():
    rows = []
    pats = [(f'{ROOT}/Pi-sweep/**/*powerlog.csv', 'pi'), (f'{ROOT}/BabelStream-sweep/build/**/*powerlog.csv', 'stream')]
    for pat, kind in pats:
        for pl in glob.glob(pat, recursive=True):
            d = os.path.dirname(pl); name = os.path.basename(d)
            if 'L40' in name or 'L4' not in name: continue
            m = re.search(r'PowerCAP(\d+)W', name)
            if m: mode, s = 'cap', int(m.group(1))
            else:
                m = re.search(r'Freq(\d+)-(\d+)', name)
                if not m or m.group(1) != '6251': continue
                mode, s = 'freq', int(m.group(2))
            p = pd.read_csv(pl, skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
            W = pd.to_numeric(p['power.draw [W]'].astype(str).str.replace('W', ''), errors='coerce')
            U = pd.to_numeric(p['utilization.gpu [%]'].astype(str).str.replace('%', ''), errors='coerce')
            perf = np.nan
            for f in glob.glob(d+'/*output*'):
                t = open(f).read()
                if kind == 'pi':
                    mm = re.search(r'Execution time \(s\):\s*([\d.]+)', t)
                    if mm: perf = 1/float(mm.group(1))                       # runs per second
                else:                                                         # Triad: bytes / average iteration time
                    mm = re.search(r'^Triad,(\d+),(\d+),(\d+),([\d.]+),([\d.eE-]+),([\d.eE-]+),([\d.eE-]+)', t, re.M)
                    if mm: perf = 3*int(mm.group(2))*int(mm.group(3))/float(mm.group(7))/1e9   # GB/s
            rows.append(dict(kind=kind, mode=mode, s=s, W=W[U >= 85].mean(), perf=perf, dir=name))
    return pd.DataFrame(rows).drop_duplicates(subset=['kind', 'mode', 'dir']).dropna(subset=['W', 'perf'])

def hinge(f, W):                                  # Eq. (1) by profile least squares, 5 MHz grid, a2 >= 0
    best = None
    for ft in np.arange(f.min()+60, f.max()-60, 5.):
        A = np.c_[np.ones_like(f), f, np.clip(f-ft, 0, None)**2]; th, *_ = np.linalg.lstsq(A, W, rcond=None)
        if th[2] < 0: continue
        r = ((A@th-W)**2).sum()
        if best is None or r < best[0]: best = (r, ft, *th)
    r, ft, W0, b1, a2 = best; return dict(ft=float(ft), W0=float(W0), b1=float(b1), a2=float(a2), rmse=float(np.sqrt(r/len(f))))

X = runs(); O = {}
pi = X[(X.kind == 'pi') & (X['mode'] == 'freq')].groupby('s').agg(W=('W', 'mean'), Wsd=('W', 'std'), perf=('perf', 'mean'), n=('W', 'size')).reset_index()
st = X[(X.kind == 'stream') & (X['mode'] == 'freq')].groupby('s').agg(W=('W', 'mean'), Wsd=('W', 'std'), perf=('perf', 'mean'), n=('W', 'size')).reset_index()
for x in (pi, st): x['E'] = x.W/x.perf
# v68: below 300 MHz the Triad bandwidth falls as the clock rises (260 GB/s at 255 MHz to the 236 GB/s plateau at 300 MHz, in
# both repetitions), which a memory-bound kernel cannot do; clocks below 300 MHz more than 1 % above the 600-1100 MHz plateau
# are excluded (listed in numbers_synthetic.json)
plat0 = st[st.s.between(600, 1100)].perf.median(); bad = (st.s < 300) & (st.perf > 1.01*plat0)
st_excl = st[bad].copy(); st = st[~bad].reset_index(drop=True)
st['Esm'] = st.E
# --- Pi solver: Theorem 1
h = hinge(pi.s.values.astype(float), pi.W.values); Pi = h['W0']/(h['a2']*h['ft']**2); fcb = h['ft']*np.sqrt(1+Pi)
k = (pi.perf/pi.s).median(); Emin = pi.E.min(); fopt = int(pi.s[pi.E.idxmin()])
O['pi'] = dict(n_runs=int(pi.n.sum()), n_clocks=int(len(pi)), clock_range=[int(pi.s.min()), int(pi.s.max())], power_range=[float(pi.W.min()), float(pi.W.max())],
               perf_per_clock_cv=float((pi.perf/pi.s).std()/(pi.perf/pi.s).mean()), fit=h, Pi=float(Pi), f_cb=float(fcb), f_opt=fopt,
               fopt_over_ft=float(fopt/h['ft']), cost_at_fcb=float(np.interp(fcb, pi.s, pi.E)/Emin-1), cost_at_ft=float(np.interp(h['ft'], pi.s, pi.E)/Emin-1),
               cost_at_max=float(pi.E.iloc[-1]/Emin-1), W_at_opt=float(pi.W[pi.E.idxmin()]),
               rep_power_sd_med=float((pi.Wsd/pi.W)[pi.n > 1].median()))
# --- Triad: Theorem 3
Es = st.Esm.min(); plat = st[st.s.between(600, 1100)].perf.median()
ht = hinge(st.s.values.astype(float), st.W.values)
O['triad'] = dict(n_runs=int(st.n.sum()), fit=ht, W0_minus_pi_W0=float(ht['W0']-h['W0']), bw_210=float(st.set_index('s').perf[210]), bw_plateau_600_1100=float(plat), bw_max_clock=float(st.perf.iloc[-1]),
                  f_opt_smoothed=int(st.s[st.Esm.idxmin()]), opt_band=[int(st.s[st.Esm <= Es*1.06].min()), int(st.s[st.Esm <= Es*1.06].max())],
                  cost_at_ft=float(np.interp(h['ft'], st.s, st.Esm)/Es-1), cost_at_max=float(st.Esm.iloc[-1]/Es-1), W_at_opt=float(st.W[st.Esm.idxmin()]),
                  excluded_clocks_bw={int(s): float(b) for s, b in zip(st_excl.s, st_excl.perf)}, f_opt=int(st.s[st.E.idxmin()]), fopt_over_ft=float(st.s[st.E.idxmin()]/h['ft']),
                  rep_power_sd_med=float((st.Wsd/st.W)[st.n > 1].median()))
# --- power caps: Theorem 5(ii)
for kind, ref, Eref in (('pi', pi, Emin), ('stream', st, Es)):
    c = X[(X.kind == kind) & (X['mode'] == 'cap')].copy(); c['E'] = c.W/c.perf
    d = dict(caps=[int(c.s.min()), int(c.s.max())], n=int(len(c)), power_range=[float(c.W.min()), float(c.W.max())],
             best_cap=int(c.s[c.E.idxmin()]), penalty=float(c.E.min()/Eref-1))
    if kind == 'pi': d['effective_clock_range'] = [float((c.perf/k).min()), float((c.perf/k).max())]
    O['cap_'+kind] = d
json.dump(O, open('numbers_synthetic.json', 'w'), indent=1); print(json.dumps(O, indent=1))

# --- figure (paper style)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'TeX Gyre Termes', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.5,
 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.4,
 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.edgecolor': '#666666', 'legend.frameon': False})
GRAY, RED, GRN = '#666666', '#c0504d', '#00785f'
ff = np.linspace(210, 2040, 400); Em = (h['W0']+h['b1']*ff+h['a2']*np.clip(ff-h['ft'], 0, None)**2)/(k*ff)
cp = X[(X.kind == 'pi') & (X['mode'] == 'cap')]; cs = X[(X.kind == 'stream') & (X['mode'] == 'cap')]
fig, ax = plt.subplots(1, 3, figsize=(3.45, 1.55), gridspec_kw=dict(wspace=0.45))
a = ax[0]; a.plot(pi.s, pi.E/Emin, 'o', ms=1.4, color='#257de0'); a.plot(ff, Em/Emin, '-', color='#191919', lw=0.9)
a.axvline(h['ft'], color=GRAY, ls=':', lw=0.7); a.text(h['ft']-30, 2.75, r'$f_t$', ha='right', fontsize=7, color=GRAY)
a.axvline(fcb, color=RED, ls='--', lw=0.7); a.text(fcb+30, 2.75, r'$f_{cb}$', fontsize=7, color=RED)
a.axhline((cp.W/cp.perf).min()/Emin, color=GRN, lw=0.8, ls='-.')
a.set_ylim(0.95, 3.0); a.set_xlabel('SM clock [MHz]'); a.set_ylabel('energy / minimum'); a.set_title('L4: Pi', fontsize=7, pad=2)
b = ax[1]; b.plot(st.s, st.E/Es, 'o', ms=1.4, color='#f47230'); b.axvline(h['ft'], color=GRAY, ls=':', lw=0.7)
b.text(h['ft']+30, 1.42, r'$f_t$', fontsize=7, color=GRAY)
fopt_st = int(st.s[st.E.idxmin()]); b.axvline(fopt_st, color='#c0561a', ls='--', lw=0.7)   # v70: measured Triad optimum
b.text(fopt_st+30, 1.30, r'$f^*_E$', fontsize=7, color='#c0561a')
b.axhline((cs.W/cs.perf).min()/Es, color=GRN, lw=0.8, ls='-.')
b.set_ylim(0.95, 1.5); b.set_xlabel('SM clock [MHz]'); b.set_title('L4: Triad', fontsize=7, pad=2)
c = ax[2]; L = pd.read_csv('l40_pi_points.csv'); N4 = json.load(open('numbers_l40.json')); h4 = N4['fit']; E4 = L.E.min()
k4 = float(np.median(L[L.src == 'clock'].perf/L[L.src == 'clock'].f)); f4 = np.linspace(210, 2490, 400)
c.plot(L[L.src == 'clock'].f, L[L.src == 'clock'].E/E4, 'o', ms=1.4, color='#6a4ce2')
c.plot(L[L.src != 'clock'].f, L[L.src != 'clock'].E/E4, 's', ms=1.8, mfc='white', mec='#6a4ce2', mew=0.6)
c.plot(f4, (h4['W0']+h4['b1']*f4+h4['a2']*np.clip(f4-h4['ft'], 0, None)**2)/(k4*f4)/E4, '-', color='#191919', lw=0.9)
c.axvline(h4['ft'], color=GRAY, ls=':', lw=0.7); c.axvline(N4['f_cb'], color=RED, ls='--', lw=0.7)
c.text(h4['ft']-40, 2.75, r'$f_t$', ha='right', fontsize=7, color=GRAY)              # v70: label both lines
c.annotate(r'$f_{cb}$', xy=(N4['f_cb'], 2.2), xytext=(N4['f_cb']-120, 2.2), ha='right', va='center', fontsize=7, color=RED,
           arrowprops=dict(arrowstyle='-', color=RED, lw=0.5, shrinkA=0, shrinkB=0))
c.set_ylim(0.95, 3.0); c.set_xlabel('SM clock [MHz]'); c.set_title('L40: Pi', fontsize=7, pad=2)
fig.savefig(f'{FIG}/fig_l4_synth.pdf'); fig.savefig(f'{FIG}/fig_l4_synth_chk.png', dpi=300); plt.close(fig)
