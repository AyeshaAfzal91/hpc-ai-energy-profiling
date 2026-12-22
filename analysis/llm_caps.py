"""LLM decode on the H200: best cap vs best clock per workload (Fig. 6a circles, RQ5 text).
Input: LLM-sweep/derived/fig2_fig3_decode_rows.csv of the dataset (mean over repetitions per configuration).
Writes llm_caps_vs_clock.csv and prints the numbers quoted in the paper.
Usage: python3 llm_caps.py <dataset-root>"""
import sys, os, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
der = pd.read_csv(f'{sys.argv[1]}/LLM-sweep/derived/fig2_fig3_decode_rows.csv', low_memory=False); der['L'] = der.output_tokens_per_sample
K = ['arch', 'L', 'batch_size']; c = der[der.sweep_type == 'clock']; p = der[der.sweep_type == 'power']
gc = c.groupby(K+['sm_clock_mhz_target']).agg(e=('energy_per_token_mj', 'mean'), W=('avg_power_w', 'mean')).reset_index()
gp = p.groupby(K+['power_cap_w']).agg(e=('energy_per_token_mj', 'mean'), W=('avg_power_w', 'mean')).reset_index()
GP = {k: g for k, g in gp.groupby(K)}; rows = []
for k, g in gc.groupby(K):
    if k not in GP: continue
    i = g.e.idxmin(); pc = GP[k]
    rows.append(dict(zip(K, k), nclk=len(g), fopt=g.sm_clock_mhz_target[i], Wstar=g.W[i], emin=g.e[i], ecap=pc.e.min(), capmin=pc.power_cap_w.min(), ncap=len(pc)))
M = pd.DataFrame(rows); M['ratio'] = M.ecap/M.emin; M['x'] = M.Wstar/M.capmin
M.to_csv('llm_caps_vs_clock.csv', index=False)
M5 = M[M.nclk == 5]; u = M5[M5.x < 1]; r = M5[M5.x >= 1]
print('workloads (5 clocks and caps)', len(M5), '| unreachable', len(u), 'W* %.0f-%.0f W, mean +%.1f%%' % (u.Wstar.min(), u.Wstar.max(), 100*(u.ratio.mean()-1)),
      '| reachable', len(r), 'mean +%.1f%%, range %.1f to %.1f%%' % (100*(r.ratio.mean()-1), 100*(r.ratio.min()-1), 100*(r.ratio.max()-1)))
