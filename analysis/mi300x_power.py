"""Per-clock MI300X board power: mean of power_usage over each amd-smi log
(Gromacs-MI300X-frequency/<f>/<bench>__freq_<f>MHz_powerlog.csv). This reproduces the dataset's
summary CSV (efficiency_tradeoff_gromacs.csv) exactly. Writes mi300x_power_csv.json.
Usage: python3 mi300x_power.py <folder containing Gromacs-MI300X-frequency>"""
import sys, os, json, pandas as pd
R = sys.argv[1]; out = {}
for b in ['2md_start0', 'rnanvt', 'PI_large_test', 'FL_md1_berendsen', 'eag1', 'stmv_pme_nvt']:
    out[b] = {}
    for f in sorted(int(x) for x in os.listdir(f'{R}/Gromacs-MI300X-frequency') if x.isdigit()):
        out[b][f] = float(pd.read_csv(f'{R}/Gromacs-MI300X-frequency/{f}/{b}__freq_{f}MHz_powerlog.csv').power_usage.mean())
json.dump(out, open('mi300x_power_csv.json', 'w'), indent=1)
