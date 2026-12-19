#!/usr/bin/env python3
"""Redraw the four figures of the PPAM 2026 camera-ready (CP049) from the packed data.

    python3 scripts/reproduce.py [--data DATA_DIR] [--out OUT_DIR] [--provenance FILE]

The figure scripts in scripts/ are the unmodified versions that drew the camera-ready figures. They hold
absolute cluster paths; this driver points them at DATA_DIR instead and writes to OUT_DIR:
  Fig 1a/1b  ncu_vllm/plot_roofline_vllm.py   <- DATA/ncu_vllm/*_raw.csv
  Fig 2a/2b  fig_heatmaps.py                  <- DATA/derived/fig2_fig3_decode_rows.csv (the rows the published load kept)
  Fig 3      fig_pareto_decode.py             <- DATA/derived/fig2_fig3_decode_rows.csv
             --raw: both re-load DATA/results/*.csv with plot_hypothesis_tests.load_all_data instead (see README:
             two raw files hold 40 configurations measured twice; the loader's unstable sort picks one of each pair
             depending on how many files it reads, so a raw re-load differs from the published figure in 15 rows)
  Fig 4      fig_total_request.py             <- DATA/results_v2/prefill_v2/prefill_v2_*.csv + DATA/results/decode_*.csv
--provenance writes the source files of every row each figure draws (used to pick the packed files).
"""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "redrawn"))
ap.add_argument("--provenance", default="")
ap.add_argument("--raw", action="store_true", help="Figs 2-3 from the raw CSVs instead of the derived rows")
a = ap.parse_args()
DATA, OUT = os.path.abspath(a.data), os.path.abspath(a.out)
CWD0 = os.getcwd()
os.makedirs(OUT, exist_ok=True)
os.environ["NCU_VLLM_RESULTS"] = os.path.join(DATA, "ncu_vllm")
# the packed scripts first; the scripts' own sys.path inserts of the cluster path are then harmless off-cluster
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ncu_vllm"))
_chdir = os.chdir
os.chdir = lambda p: _chdir(p) if os.path.isdir(p) else None   # fig_total_request chdirs to the cluster path

import plot_hypothesis_tests as P
P.RESULTS_DIR = os.path.join(DATA, "results")

# Fig 1
import plot_roofline_vllm as RF
RF.OUTDIR = OUT
RF.main()

# Fig 2
import fig_heatmaps as H
H.P.RESULTS_DIR = P.RESULTS_DIR
ROWS = os.path.join(DATA, "derived", "fig2_fig3_decode_rows.csv")
if not a.raw:
    import pandas as pd
    _rows = pd.read_csv(ROWS, low_memory=False, float_precision="round_trip")   # exact floats
    H.load = lambda: _rows.copy()
dfh = H.load()
H.draw(dfh, 4096, 1024, os.path.join(OUT, "optimal_clock_vs_bs_decode_v2.pdf"))
H.draw(dfh, 16384, 4096, os.path.join(OUT, "optimal_clock_vs_bs_decode_16k_v2.pdf"))

# Fig 3
import fig_pareto_decode as PD
PD.P.RESULTS_DIR = P.RESULTS_DIR
if not a.raw:
    PD.load = H.load
PD.main(os.path.join(OUT, "pareto_dvfs_decode_v2.pdf"))

# Fig 4
import regen_prefill_figures_v2 as R
R.D = DATA                                            # decode_<tag>.csv are read from D/results at call time
R.V2_DIR = os.path.join(DATA, "results_v2", "prefill_v2")
import fig_total_request as T
T.R = R
T.OUT = os.path.join(OUT, "total_request_energy_v2.pdf")
T.main()

if a.provenance:
    # the rows each figure draws, by source file (superset filters that mirror the scripts' selections)
    import pandas as pd
    archs, bss = P.PRIMARY_ARCHS, [1, 4, 8, 16, 32]
    base = dfh[(dfh.phase == "decode") & dfh.arch.isin(archs) & dfh.batch_size.isin(bss)
               & dfh.sweep_type.isin(["clock", "power"])]
    used = set(base[base.seq_len.isin([1024, 4096, 16384])]._src)            # Fig 2: 4K (fallback 1K), 16K (fallback 4K)
    used |= set(base[base.seq_len.isin([1024, 8192, 16384, 32768])]._src)   # Fig 3
    used |= {f"decode_{t}.csv" for t in ["qwen3-4b", "qwen3.5-4b", "nemotron-nano-4b", "minitron-4b-gqa",
                                          "minitron-4b-mla"]}               # Fig 4 decode side
    with open(os.path.join(CWD0, a.provenance), "w") as f:   # fig_total_request changes the working directory
        f.write("\n".join(sorted(used)) + "\n")
    print(f"provenance: {len(used)} files in results/ -> {a.provenance}")
print("redrawn into", OUT)
