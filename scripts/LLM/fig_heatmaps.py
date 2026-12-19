#!/usr/bin/env python3
"""Decode DVFS heatmaps for the PPAM camera-ready (Figure 2).

Same data and the same cell values as plot_optimal_clock_vs_bs() in
dense/plot_hypothesis_tests.py, which drew the published version (decode
phase; target 4096 with fallback 1024, and target 16384 with fallback 4096).
Presentation changes only:
  * no figure title (the caption carries it); "energy-optimal" wording;
  * larger cell numbers and labels, a narrower figure, row labels on the
    left panel only, and no colour bars (every cell carries its value);
  * no +-std line under the savings: cells at >=16K have a single run, where
    the published figure printed +-0.0%.
Prints every cell that falls back to the shorter sequence length.

Run (login node; results live on /anvme):
  apptainer exec --bind /hnvme/...:/hnvme/... --bind /anvme/...:/anvme/... \
    --home /hnvme/workspace/ihpc125h-model/.fakehome dense/vllm_26.03.sif \
    python3 dense/illusion_revision/fig_heatmaps.py
"""
import os
import sys

sys.path.insert(0, "/hnvme/workspace/ihpc125h-model/dense")
os.chdir("/hnvme/workspace/ihpc125h-model/dense")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import BoundaryNorm

import plot_hypothesis_tests as P

OUTDIR = "/hnvme/workspace/ihpc125h-model/dense/illusion_revision"
BATCH = [1, 4, 8, 16, 32]
CELL_FS, TICK_FS, LABEL_FS, TITLE_FS = 23, 21, 21, 21


def load():
    df = P.load_all_data(P.RESULTS_DIR)
    key = ["model", "phase", "seq_len", "batch_size", "power_cap_w",
           "sm_clock_mhz_target", "repetition"]
    df["_is_recovered"] = df["_src"].str.startswith("recovered_").astype(int)
    return df.sort_values("_is_recovered").drop_duplicates(
        subset=[c for c in key if c in df.columns], keep="first")


def matrices(df, target_sl, fallback_sl):
    archs = P.PRIMARY_ARCHS
    clk_sub = df[(df.sweep_type == "clock") & (df.phase == "decode")]
    pwr_sub = df[(df.sweep_type == "power") & (df.phase == "decode")]
    opt_clk = np.full((len(archs), len(BATCH)), np.nan)
    savings = np.full_like(opt_clk, np.nan)
    optimal_ept = np.full_like(opt_clk, np.nan)
    fallbacks = []
    for i, arch in enumerate(archs):
        for j, bs in enumerate(BATCH):
            sel = lambda sl: clk_sub[(clk_sub.arch == arch) & (clk_sub.batch_size == bs)
                                     & (clk_sub.seq_len == sl)]
            g, sl = sel(target_sl), target_sl
            if g.empty or g.sm_clock_mhz_target.nunique() < 3:
                g, sl = sel(fallback_sl), fallback_sl
                fallbacks.append((arch, bs, sl))
            if g.empty:
                continue
            agg = g.groupby("sm_clock_mhz_target").energy_per_tok_mj.median()
            opt_clk[i, j] = agg.idxmin()
            optimal_ept[i, j] = agg.min()
            pg = pwr_sub[(pwr_sub.arch == arch) & (pwr_sub.batch_size == bs)
                         & (pwr_sub.seq_len == sl)]
            if not pg.empty:
                best_cap = pg.groupby("power_cap_w").energy_per_tok_mj.median().min()
                if pd.notna(best_cap) and best_cap > 0:
                    savings[i, j] = (1 - agg.min() / best_cap) * 100
    return archs, opt_clk, savings, optimal_ept, fallbacks


def draw(df, target_sl, fallback_sl, out):
    archs, opt_clk, savings, ept, fallbacks = matrices(df, target_sl, fallback_sl)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True)

    def frame(ax, title):
        ax.set_xticks(range(len(BATCH)))
        ax.set_xticklabels(BATCH, fontsize=TICK_FS)
        ax.set_yticks(range(len(archs)))
        ax.set_yticklabels(archs, fontsize=TICK_FS)
        ax.tick_params(length=0)
        ax.set_xlabel("Batch size", fontsize=LABEL_FS)
        ax.set_title(title, fontsize=TITLE_FS)

    def cells(ax, m, fmt, white):
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if not np.isnan(v):
                    ax.text(j, i, fmt(v), ha="center", va="center", fontsize=CELL_FS,
                            fontweight="bold", color="white" if white(v) else "black")

    ax = axes[0]
    ax.imshow(opt_clk, cmap=plt.cm.RdYlGn_r,
              norm=BoundaryNorm([0, 585, 982, 1387, 1785, 1980], plt.cm.RdYlGn_r.N),
              aspect="auto")
    cells(ax, opt_clk, lambda v: f"{int(v)}", lambda v: v > 1200)
    frame(ax, "Energy-optimal SM clock (MHz)")

    ax = axes[1]
    vmax = max(40, float(np.nanmax(savings)))
    vmin = min(0, float(np.nanmin(savings)))
    ax.imshow(savings, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
    cells(ax, savings, lambda v: f"{v:.0f}%", lambda v: v > 25 or v < -5)
    frame(ax, "Saving vs. best power cap")

    ax = axes[2]
    valid = ept[~np.isnan(ept)]
    norm = (mcolors.LogNorm(vmin=max(valid.min(), 0.01), vmax=valid.max())
            if valid.max() / max(valid.min(), 1e-6) > 20 else None)
    ax.imshow(ept, cmap="YlOrRd", norm=norm, aspect="auto")
    med = np.median(valid)
    cells(ax, ept, lambda v: f"{v:.0f}" if v >= 100 else f"{v:.1f}",
          lambda v: norm is not None and v > med)
    frame(ax, "Energy per token (mJ)")

    plt.tight_layout(w_pad=0.6)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=60, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
    print(f"  cells falling back to {fallback_sl}: {fallbacks}")
    return opt_clk, savings, ept


if __name__ == "__main__":
    P.apply_style() if hasattr(P, "apply_style") else None
    df = load()
    draw(df, 4096, 1024, f"{OUTDIR}/optimal_clock_vs_bs_decode_v2.pdf")
    draw(df, 16384, 4096, f"{OUTDIR}/optimal_clock_vs_bs_decode_16k_v2.pdf")
