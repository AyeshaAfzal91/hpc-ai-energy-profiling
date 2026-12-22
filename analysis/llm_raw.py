"""LLM decode on H200 from the per-run logs of [ma2026ppam] (CP049 figure data pack).
Uses data/derived/fig2_fig3_decode_rows.csv: the de-duplicated decode rows behind the published figures.
Writes llm_numbers.json and ppam_data_raw.py (Fig. 7 inputs)."""
import sys, json, numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else '../../llmraw/x/CP049_figure_data'
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
der = pd.read_csv(f'{ROOT}/data/derived/fig2_fig3_decode_rows.csv', low_memory=False)
der['L'] = der.output_tokens_per_sample
c = der[der.sweep_type == 'clock']; p = der[der.sweep_type == 'power']
K = ['arch', 'L', 'batch_size']
gc = c.groupby(K+['sm_clock_mhz_target']).agg(e=('energy_per_token_mj', 'mean'), sd=('energy_per_token_mj', 'std'), n=('energy_per_token_mj', 'size'),
                                              tps=('tokens_per_sec', 'mean'), W=('avg_power_w', 'mean')).reset_index()
gp = p.groupby(K+['power_cap_w']).agg(e=('energy_per_token_mj', 'mean'), sd=('energy_per_token_mj', 'std'), n=('energy_per_token_mj', 'size'),
                                      W=('avg_power_w', 'mean')).reset_index()
GR = [390, 780, 1185, 1590, 1980]
rows = []
for k, g in gc.groupby(K):
    g = g.set_index('sm_clock_mhz_target')
    fo = g.e.idxmin(); r = dict(zip(K, k), fopt=fo, emin=g.e.min(), nclk=len(g))
    if len(g) == 5:
        tmax = g.tps.max(); fthr = min(f for f in GR if g.tps[f] >= 0.95*tmax)
        r.update(edef=g.e[1980], tl=1-g.tps[fo]/tmax, fthr=fthr, thr_cost=g.e[fthr]/g.e[fo]-1, steps=GR.index(fo)-GR.index(fthr))
    rows.append(r)
OA = pd.DataFrame(rows); O = OA[OA.nclk == 5].copy()
bc = gp.groupby(K).e.min().rename('ecap')
Mx = OA.set_index(K).join(bc, how='inner'); Mx['gain'] = 1-Mx.emin/Mx.ecap
cv = (gc.sd/gc.e)[gc.n >= 2]
both = der.dropna(subset=['counter_energy_mj', 'energy_mj']); both = both[both.counter_energy_mj > 0]
dev = both.energy_mj/both.counter_energy_mj-1
a1980 = c[c.sm_clock_mhz_target == 1980].sm_clock_mhz_actual
O50 = OA[OA.L.isin([4096, 16384])]
N = dict(
    runs_clock=int(len(c)), runs_cap=int(len(p)), reps_median=float(gc.n.median()),
    n_complete=int(len(O)), opt_counts={int(k): int(v) for k, v in O.fopt.value_counts().items()},
    n50=int(len(O50)), opt50={int(k): int(v) for k, v in O50.fopt.value_counts().items()},
    cv_median=float(cv.median()), cv_p90=float(cv.quantile(.9)), cv_max=float(cv.max()),
    counter_n=int(len(both)), counter_med=float(dev.median()), counter_p95=float(dev.abs().quantile(.95)), counter_max=float(dev.abs().max()),
    ceil_share_1830=float((a1980 == 1830).mean()), ceil_median=float(a1980.median()),
    tl_median=float(O.tl.median()), tl_p90=float(O.tl.quantile(.9)), saving_vs_1980_median=float((1-O.emin/O.edef).median()),
    thr_agree=int((O.steps == 0).sum()), thr_within1=int((O.steps.abs() <= 1).sum()), thr_cost_mean=float(O.thr_cost.mean()),
    thr_steps={int(k): int(v) for k, v in O.steps.value_counts().items()},
    gain_bs32_16k={a: float(Mx.loc[(a, 16384, 32), 'gain']) for a in Mx.reset_index().arch.unique() if (a, 16384, 32) in Mx.index},
    fopt_median_by_arch_bs={f'{a}|{b}': float(v) for (a, b), v in O.groupby(['arch', 'batch_size']).fopt.median().items()},
)
json.dump(N, open(f'{OUT}/llm_numbers.json', 'w'), indent=1)
ARCH = ['GQA', 'GDN', 'Mamba2', 'GQA-ctrl', 'MLA']; BS = [1, 4, 8, 16, 32]
OPT = {L: {A: [int(OA[(OA.arch == A) & (OA.L == L) & (OA.batch_size == b)].fopt.iloc[0]) for b in BS] for A in ARCH} for L in [4096, 16384]}
gfull = OA.set_index(K).join(bc, how='left')
SAV = {L: {A: [round(100*float(1-gfull.loc[(A, L, b), 'emin']/gfull.loc[(A, L, b), 'ecap']), 2) for b in BS] for A in ARCH} for L in [4096, 16384]}
with open(f'{OUT}/ppam_data_raw.py', 'w') as fh:
    fh.write('# Computed by llm_raw.py from the per-run decode logs of [ma2026ppam] (mean over repetitions).\n')
    fh.write(f'ARCH={ARCH!r}; BS={BS!r}\nOPT={OPT!r}\nSAVE_VS_CAP={SAV!r}\nGRID={GR!r}\n')
print(json.dumps(N, indent=1))
