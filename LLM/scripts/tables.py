#!/usr/bin/env python3
"""Recompute the two measurement tables of the CP049 camera-ready from the packed decode rows.

    python3 scripts/tables.py [--data DATA_DIR]

Table 1 (tab:policy)          decode SM clock with the largest energy saving at <= 5 % throughput loss, 1024 output
                              tokens, batch 1 / 16 / 32. Baseline = the highest clock (1980 MHz); throughput and energy
                              per token are medians over repetitions (plot_hypothesis_tests._sweep_pareto_points).
Table 2 (tab:powercap-actual) power-limit sweep at batch 1 and 1024 output tokens: median actual SM clock and median
                              average power per limit (repetition 0 dropped as in the loader).
Writes DATA/derived/table1_policy.csv and DATA/derived/table2_powercap.csv and prints both.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_hypothesis_tests as P

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
a = ap.parse_args()
D = os.path.abspath(a.data)
rows = pd.read_csv(os.path.join(D, "derived", "fig2_fig3_decode_rows.csv"), low_memory=False,
                   float_precision="round_trip")

t1 = []
for arch in ["GQA", "GQA-ctrl", "MLA", "GDN", "Mamba2"]:
    for bs in (1, 16, 32):
        pts = P._sweep_pareto_points(rows, arch, "decode", bs, 1024, "clock", False)
        ok = [p for p in pts if p[0] <= 5.0]
        best = max(ok, key=lambda p: p[1])
        t1.append(dict(arch=arch, batch_size=bs, clock_mhz=int(best[3]), energy_saving_pct=round(best[1], 1),
                       throughput_loss_pct=round(best[0], 1)))
t1 = pd.DataFrame(t1)

s = rows[(rows.sweep_type == "power") & (rows.phase == "decode") & (rows.batch_size == 1) & (rows.seq_len == 1024)]
t2 = (s[s.arch.isin(["GQA", "GDN", "MLA"])].groupby(["power_cap_w", "arch"])
      .agg(sm_clock_mhz_actual=("sm_clock_mhz_actual", "median"), power_w=("avg_power_w", "median"),
           runs=("avg_power_w", "size")).reset_index())

t1.to_csv(os.path.join(D, "derived", "table1_policy.csv"), index=False)
t2.to_csv(os.path.join(D, "derived", "table2_powercap.csv"), index=False)
print("Table 1"); print(t1.pivot(index="arch", columns="batch_size", values=["clock_mhz", "energy_saving_pct"]).to_string())
print("\nTable 2"); print(t2.pivot(index="power_cap_w", columns="arch", values=["sm_clock_mhz_actual", "power_w"]).to_string())
