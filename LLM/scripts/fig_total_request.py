#!/usr/bin/env python3
"""Total request energy figure for the PPAM camera-ready.

Same data and the same clock selection as fig_total_request_energy() in
dense/regen_prefill_figures_v2.py, which drew the published version
(reproduced pixel-identically from the current code and data on 2026-10-09).
Presentation changes only: no figure title (the caption carries it), literal
tick values instead of powers, and labels sized for the paper.

Prefill windows: every BS=32 prefill runs >= 2 s.  BS=1 prefills run
0.3-1.1 s, short for the 10 Hz NVML energy counter, and BS=1 has no 4K
prefill measurement, so its 4K panel falls back to the nearest measured
length.  ROWS selects which batch sizes to draw.

Run (login node; results live on /anvme):
  apptainer exec --bind /hnvme/...:/hnvme/... --bind /anvme/...:/anvme/... \
    --home /hnvme/workspace/ihpc125h-model/.fakehome dense/vllm_26.03.sif \
    python3 dense/illusion_revision/fig_total_request.py
"""
import os
import sys

sys.path.insert(0, "/hnvme/workspace/ihpc125h-model/dense")
os.chdir("/hnvme/workspace/ihpc125h-model/dense")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import regen_prefill_figures_v2 as R   # applies plot_style (cmss10) on import

# Camera-ready draws BS=32 only (user decision 2026-10-09: BS=1 prefill windows are too short).
ROWS = [int(b) for b in os.environ.get("ROWS", "32").split(",")]
OUT = "/hnvme/workspace/ihpc125h-model/dense/illusion_revision/total_request_energy_v2.pdf"

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 12})


def tok_label(v, _):
    v = int(round(v))
    return f"{v // 1024}K" if v >= 1024 else str(v)


def joule_label(v, _):
    return f"{int(round(v)):,}"


def main():
    pf, dec = R.load_prefill_v2(), R.load_decode_clock()
    # 4K and 16K only: at BS=32 x 32K, GQA and GDN have no decode runs, and the
    # original nearest-length fallback paired their 32K prefill with 16K decode.
    pf_ctxs = [4096, 16384]
    dlens = np.array([256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    pf_med = pf.groupby(["arch", "batch_size", "seq_len"])["energy_per_token_mj"].median()

    fig, axes = plt.subplots(len(ROWS), len(pf_ctxs),
                             figsize=(3.8 * len(pf_ctxs), 3.4 * len(ROWS) + 0.6),
                             sharex=True, squeeze=False)
    for ri, bs in enumerate(ROWS):
        for ci, ctx in enumerate(pf_ctxs):
            ax = axes[ri][ci]
            for arch in R.PRIMARY_ARCHS:
                try:
                    pf_ept = pf_med.loc[(arch, bs, ctx)]
                except KeyError:    # same nearest-length fallback as the original
                    try:
                        cand = pf_med.xs((arch, bs), level=("arch", "batch_size"))
                        pf_ept = cand.iloc[(cand.index - ctx).map(abs).argsort()[0]]
                    except Exception:
                        continue
                for mode, ls in (("pareto5", "-"), ("min", "--")):
                    seqs = sorted(dec[(dec.arch == arch) & (dec.batch_size == bs)]
                                  .seq_len.dropna().unique())
                    if not seqs:
                        continue
                    near = min(seqs, key=lambda s: abs(s - ctx))
                    d_ept = R.decode_opt_ept(dec, arch, bs, near, mode)
                    if d_ept is None:
                        continue
                    tot = pf_ept * ctx + d_ept * dlens
                    ax.plot(dlens, tot / 1000.0, ls=ls, lw=1.8 if ls == "-" else 1.1,
                            marker=R.ARCH_MARKER[arch] if ls == "-" else None,
                            markersize=5, color=R.ARCH_COLOR[arch],
                            label=arch if ls == "-" else None)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(mticker.FixedLocator([256, 1024, 4096, 16384]))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(tok_label))
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(joule_label))
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            if ri == len(ROWS) - 1:
                ax.set_xlabel("Output tokens")
            if ci == 0:
                ax.set_ylabel(f"BS={bs}\nTotal request energy (J)")
            if ri == 0:
                ax.set_title(f"{ctx // 1024}K input tokens")
            ax.grid(True, which="both", alpha=0.2)
    axes[0][0].legend(loc="upper left", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=70, bbox_inches="tight")
    print(f"saved {OUT} (rows BS={ROWS})")


if __name__ == "__main__":
    main()
