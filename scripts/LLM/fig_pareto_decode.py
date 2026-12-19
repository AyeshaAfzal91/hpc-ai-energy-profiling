#!/usr/bin/env python3
"""Decode DVFS Pareto figure for the PPAM camera-ready (Figure 3).

Same data and layout as plot_pareto_dvfs() in dense/plot_hypothesis_tests.py,
which drew the published version (reproduced pixel-identically from the
current code and data on 2026-10-09).  Readability changes only:
  * the 390 MHz / 1980 MHz text next to every curve's end points is gone; the
    diamond / square markers carry that, and the legend names them.  A curve
    whose lowest or highest swept clock differs from 390 / 1980 MHz keeps its
    label, so the legend never claims a frequency a point does not have.
  * GDN and Mamba2 panels span at least 60 tok/s on x, so run-to-run noise of
    a few tok/s no longer fills the panel.
  * Every curve's Pareto-5% optimum gets a star, including optima that sit on
    the 390 MHz end point (13 of GDN's 19 curves); the published figure only
    covered those through the end-point label removed above.
  * Optimum labels sit in one column per panel: a fixed x anchor right of the
    data, equal vertical spacing ordered by the stars' height, and a thin
    leader line from each label to its star.

Run (login node; results live on /anvme):
  apptainer exec --bind /hnvme/...:/hnvme/... --bind /anvme/...:/anvme/... \
    --home /hnvme/workspace/ihpc125h-model/.fakehome dense/vllm_26.03.sif \
    python3 dense/illusion_revision/fig_pareto_decode.py [out.pdf]
"""
import os
import sys

sys.path.insert(0, "/hnvme/workspace/ihpc125h-model/dense")
os.chdir("/hnvme/workspace/ihpc125h-model/dense")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

import plot_hypothesis_tests as P

MIN_MHZ, MAX_MHZ = 390, 1980
MIN_SPAN_TPS = {"GDN": 60.0, "Mamba2": 60.0}

SEQ_COLOR_MAP = {1024: "#1565C0", 4096: "#00838F", 8192: "#2E7D32",
                 16384: "#E65100", 32768: "#AD1457"}
BS_ROW_LABELS = {1: "BS=1\n(latency-sensitive)", 4: "BS=4\n(online serving)",
                 8: "BS=8", 16: "BS=16\n(throughput / offline)",
                 32: "BS=32\n(large batch)"}


def load():
    df = P.load_all_data(P.RESULTS_DIR)
    key = ["model", "phase", "seq_len", "batch_size", "power_cap_w",
           "sm_clock_mhz_target", "repetition"]
    df["_is_recovered"] = df["_src"].str.startswith("recovered_").astype(int)
    return df.sort_values("_is_recovered").drop_duplicates(
        subset=[c for c in key if c in df.columns], keep="first")


def main(out):
    df = load()
    phase, bs_list, sel_seqs, use_reliable = "decode", [1, 4, 8, 16, 32], \
        [1024, 8192, 16384, 32768], False
    n_bs, n_arch = len(bs_list), len(P.PRIMARY_ARCHS)
    fig, axes = plt.subplots(n_bs, n_arch, figsize=(5.5 * n_arch, 4.0 * n_bs),
                             squeeze=False)
    exceptions = []

    for row_i, bs in enumerate(bs_list):
        for col_i, arch in enumerate(P.PRIMARY_ARCHS):
            ax = axes[row_i][col_i]
            all_x, all_y, stars = [], [], []
            for sl in sel_seqs:
                color = SEQ_COLOR_MAP[sl]
                clk = P._sweep_absolute_points(df, arch, phase, bs, sl, "clock", use_reliable)
                pwr = P._sweep_absolute_points(df, arch, phase, bs, sl, "power", use_reliable)
                if clk:
                    xs = [p[0] for p in clk]
                    ys = [1000.0 / p[1] for p in clk]
                    all_x += xs; all_y += ys
                    ax.plot(xs, ys, color=color, marker="o", linestyle="-",
                            linewidth=2, markersize=6, zorder=3)
                    for idx, mk, ms, ref in ((0, "D", 9, MIN_MHZ), (-1, "s", 8, MAX_MHZ)):
                        ax.plot(xs[idx], ys[idx], color=color, marker=mk,
                                markersize=ms, markeredgecolor="k",
                                markeredgewidth=0.6, zorder=5)
                        f = int(clk[idx][3])
                        if f != ref:      # legend would be wrong here: label it
                            exceptions.append((arch, bs, sl, "min" if idx == 0 else "max", f))
                            ax.annotate(f"{f} MHz", xy=(xs[idx], ys[idx]),
                                        xytext=(5, 4), textcoords="offset points",
                                        fontsize=19, color=color, zorder=6,
                                        fontweight="bold")
                    # Pareto-5% optimum: lowest energy within 5% of the
                    # curve's best throughput (same rule as the published
                    # figure), now starred on every curve.
                    budget = 0.95 * max(xs)
                    cand = [(p[0], p[1], p[3]) for p in clk if p[0] >= budget]
                    if cand:
                        opt = min(cand, key=lambda t: t[1])
                        oy = 1000.0 / opt[1]
                        ax.plot(opt[0], oy, color=color, marker="*",
                                markersize=15, markeredgecolor="k",
                                markeredgewidth=0.6, zorder=7)
                        stars.append((opt[0], oy, f"{int(opt[2])} MHz", color))
                if pwr:
                    xs = [p[0] for p in pwr]
                    ys = [1000.0 / p[1] for p in pwr]
                    all_x += xs; all_y += ys
                    ax.plot(xs, ys, color=color, marker="^", linestyle="-",
                            linewidth=1.2, markersize=5, alpha=0.35,
                            markerfacecolor="none", markeredgewidth=1.2, zorder=2)

            if not all_x:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                        ha="center", va="center", fontsize=20, color="gray")
                continue
            x_lo, x_hi = min(all_x), max(all_x)
            y_lo, y_hi = min(all_y), max(all_y)
            x_c = (x_lo + x_hi) / 2
            x_span = max(x_hi - x_lo, x_hi * 0.02, MIN_SPAN_TPS.get(arch, 0.0))
            x_pad = x_span * 0.15
            x_lab = x_span * 0.80          # room for the optimum-label column
            x0, x1 = x_c - x_span / 2 - x_pad, x_c + x_span / 2 + x_pad + x_lab
            ax.set_xlim(x0, x1)
            y_pad = max((y_hi - y_lo) * 0.10, y_hi * 0.03)
            y0, y1 = y_lo - y_pad, y_hi + y_pad
            ax.set_ylim(y0, y1)

            # Optimum labels: one column at a fixed x, equal spacing in y,
            # ordered top to bottom like the stars so leader lines never cross.
            if stars:
                stars.sort(key=lambda t: -t[1])
                k = len(stars)
                anchor_x = (x_c + x_span / 2 + x_pad * 0.6 - x0) / (x1 - x0)
                dy = 0.16
                yc = float(np.mean([(t[1] - y0) / (y1 - y0) for t in stars]))
                top = min(max(yc + dy * (k - 1) / 2, 0.06 + dy * (k - 1)), 0.94)
                for i, (sx, sy, lab, col) in enumerate(stars):
                    ax.annotate(lab, xy=(sx, sy), xycoords="data",
                                xytext=(anchor_x, top - i * dy),
                                textcoords="axes fraction", ha="left", va="center",
                                fontsize=21, color=col, fontweight="bold", zorder=8,
                                arrowprops=dict(arrowstyle="-", color=col, lw=0.8,
                                                alpha=0.75, shrinkA=2, shrinkB=6))

            ax.set_xlabel("Throughput (tok/s)", fontsize=25)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"{x:.0f}" if x == int(x) else f"{x:.1f}"))
            if col_i == 0:
                ax.set_ylabel(BS_ROW_LABELS[bs] + "\n\ntok / J", fontsize=26)
            ax.set_title(arch, fontsize=27, fontweight="bold",
                         color=P.ARCH_COLOR.get(arch, "#333"))
            ax.tick_params(labelsize=22)
            ax.grid(True, alpha=0.3)

    handles = [Line2D([0], [0], color=SEQ_COLOR_MAP[sl], linewidth=2.5,
                      label=P.SEQ_LABELS.get(sl, str(sl)) + " output tokens") for sl in sel_seqs]
    handles += [
        Line2D([0], [0], color="gray", marker="o", linewidth=0, markersize=8,
               label="SM Clock"),
        Line2D([0], [0], color="gray", marker="^", linewidth=0, markersize=7,
               markerfacecolor="none", markeredgewidth=1.4, alpha=0.5,
               label="Power Cap"),
        Line2D([0], [0], color="gray", marker="D", linewidth=0, markersize=9,
               markeredgecolor="k", markeredgewidth=0.7,
               label=f"Min Freq ({MIN_MHZ} MHz)"),
        Line2D([0], [0], color="gray", marker="s", linewidth=0, markersize=9,
               markeredgecolor="k", markeredgewidth=0.7,
               label=f"Max Freq ({MAX_MHZ} MHz)"),
        Line2D([0], [0], color="gray", marker="*", linewidth=0, markersize=13,
               markeredgecolor="k", markeredgewidth=0.7, label="Pareto-5% Optimal"),
    ]
    plt.tight_layout()
    plt.subplots_adjust(top=0.875, hspace=0.62)
    fig.legend(handles=handles, fontsize=27, ncol=(len(handles) + 1) // 2,
               loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True,
               handlelength=1.8, columnspacing=1.2, borderpad=0.6, labelspacing=0.4)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=60, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
    print(f"end points off the legend frequencies (labelled in the plot): {len(exceptions)}")
    for e in exceptions:
        print("   ", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "/hnvme/workspace/ihpc125h-model/dense/illusion_revision/pareto_dvfs_decode_v2.pdf")
