"""Physical interpretation of the fitted model (no new measurements).
(1) core voltage at the measured optimum, (2) static-to-dynamic ratio sigma = W0/(b1 f_t) for the roofline form of Lambda,
(3) W0 against idle power at the voltage floor and at the highest clock, (4) floor leakage implied by a0 and g2 for leakage ~ V^3.
Inputs: fits.csv, numbers_ext.json (hierarchical fits), voltage_all_numbers.json, numbers_synthetic.json,
        <dataset>/Voltage-stdrun/Gromacs/*/default/*_powerlog.csv (idle samples).
Usage: python physics_extras.py <dataset-root>     Writes numbers_physics.json."""
import sys, glob, json, numpy as np, pandas as pd
ROOT = sys.argv[1]
F = pd.read_csv('fits.csv'); md = F[F.code != 'FIRESTARTER']
H = json.load(open('numbers_ext.json'))['hier']; V = json.load(open('voltage_all_numbers.json'))
SY = json.load(open('numbers_synthetic.json'))
# idle board power in P0 at zero utilization, at the floor (<= 450 MHz) and at the highest clocks (>= 1400 MHz)
rows = []
for pl in glob.glob(f'{ROOT}/Voltage-stdrun/Gromacs/*/default/*_powerlog.csv'):
    g = next(x for x in ['A100', 'A40', 'H100', 'H200'] if x in pl)
    p = pd.read_csv(pl, skipinitialspace=True); p.columns = [c.strip() for c in p.columns]
    p = p[(p['pstate'].astype(str).str.strip() == 'P0') & (p['utilization.gpu [%]'] == 0)]
    rows.append(dict(gpu=g, lo=p[p['clocks.current.sm [MHz]'] <= 450]['power.draw [W]'].median(),
                     hi=p[p['clocks.current.sm [MHz]'] >= 1400]['power.draw [W]'].median()))
I = pd.DataFrame(rows).groupby('gpu').median()
O = {}
for g in ['A40', 'A100', 'H100', 'H200', 'MI300X']:
    s = md[md.gpu == g]; ph = H[g]['phys']; fstar = float(s.fstar.median())
    sig = s.W0/(s.b1*s.ft)
    d = dict(fstar_med=fstar, sigma_med=float(sig.median()), sigma_iqr=[float(sig.quantile(.25)), float(sig.quantile(.75))],
             W0_med=float(s.W0.median()),
             V_opt_over_Vmin_powerfit=float(np.sqrt(1+ph['s']*max(fstar-ph['ft'], 0)**2)),
             leak_floor_V3_powerfit=float(ph['a0']/(1.5*ph['s'])))
    if g in V:
        g2v = V[g]['g2_voltage']
        d.update(V_opt_over_Vmin_voltage=float(np.sqrt(1+g2v*max(fstar-ph['ft'], 0)**2)), Vmax_over_Vmin=float(np.sqrt(V[g]['phiV_mean'])),
                 leak_floor_V3_voltage=float(ph['a0']/(1.5*g2v)))
    if g in I.index:
        d.update(idle_floor=float(I.loc[g, 'lo']), idle_fmax=float(I.loc[g, 'hi']), W0_minus_idle_floor=float(s.W0.median()-I.loc[g, 'lo']),
                 idle_rise_floor_to_fmax=float(I.loc[g, 'hi']-I.loc[g, 'lo']))
    O[g] = d
nv = ['A40', 'A100', 'H100', 'H200']
O['summary'] = dict(V_opt_excess_range=[min(min(O[g]['V_opt_over_Vmin_powerfit'], O[g]['V_opt_over_Vmin_voltage']) for g in nv)-1,
                                        max(max(O[g]['V_opt_over_Vmin_powerfit'], O[g]['V_opt_over_Vmin_voltage']) for g in nv)-1],
                    Vmax_excess_range=[min(O[g]['Vmax_over_Vmin'] for g in nv)-1, max(O[g]['Vmax_over_Vmin'] for g in nv)-1],
                    sigma_med_range=[min(O[g]['sigma_med'] for g in nv+['MI300X']), max(O[g]['sigma_med'] for g in nv+['MI300X'])],
                    L4_triad_minus_pi_W0=SY['triad']['W0_minus_pi_W0'])
json.dump(O, open('numbers_physics.json', 'w'), indent=1); print(json.dumps(O, indent=1))
