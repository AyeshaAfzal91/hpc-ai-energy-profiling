#!/usr/bin/env python3
"""
Regenerate the two prefill-contaminated figures of the PPAM paper
(illusion_revision/new.tex) from the corrected prefill_v2 harness data.

  1. prefill_energy_vs_seqlen.pdf  -- Fig. in Sec 6.1 (BS=16, default clock)
  2. total_request_energy.pdf      -- Fig. in Sec 6.3 (BS in {1,32} x pf_ctx)

Prefill side: results_v2/prefill_v2/*.csv (v2 harness: unique prompts,
prefix caching off; default clock ~1980 MHz free-run).
Decode side: unchanged original decode clock-sweep data (uncontaminated);
min-energy / pareto-5% clock selection replicated from plot_hypothesis_tests.

Writes into BOTH dense/analysis_plots/ and dense/figures/ (graphicspath
order in new.tex tries figures/ first).
"""
from __future__ import annotations
import glob
import os
import sys

import numpy as np
import pandas as pd

D = "/hnvme/workspace/ihpc125h-model/dense"
sys.path.insert(0, D)
from plot_style import apply_style
apply_style()
import matplotlib.pyplot as plt

V2_DIR = f"{D}/results_v2/prefill_v2"
OUTS   = [f"{D}/analysis_plots", f"{D}/figures"]

TAG2ARCH = {"qwen3-4b": "GQA", "qwen3.5-4b": "GDN", "nemotron-nano-4b": "Mamba2",
            "minitron-4b-gqa": "GQA-ctrl", "minitron-4b-mla": "MLA"}
PRIMARY_ARCHS = ["GQA", "GDN", "Mamba2", "GQA-ctrl", "MLA"]
ARCH_COLOR = {"GQA": "#2196F3", "GDN": "#4CAF50", "Mamba2": "#FF9800",
              "GQA-ctrl": "#9C27B0", "MLA": "#E91E63"}
ARCH_MARKER = {"GQA": "o", "GDN": "s", "Mamba2": "^", "GQA-ctrl": "D", "MLA": "P"}


def save(fig, name):
    for out in OUTS:
        fig.savefig(os.path.join(out, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name} -> analysis_plots/ + figures/")


def load_prefill_v2() -> pd.DataFrame:
    dfs = []
    for f in glob.glob(f"{V2_DIR}/prefill_v2_*.csv"):
        tag = os.path.basename(f)[len("prefill_v2_"):-len(".csv")]
        if tag not in TAG2ARCH:
            continue
        d = pd.read_csv(f)
        d["arch"] = TAG2ARCH[tag]
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["quant_label"] == "bf16"].copy()
    for c in ["energy_per_token_mj", "tokens_per_sec", "latency_s"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # NVML energy counter is unreliable for very short runs
    df = df[df["latency_s"] >= 0.15]
    return df


def load_decode_clock() -> pd.DataFrame:
    """Original decode clock sweeps (uncontaminated)."""
    files = {"qwen3-4b": "GQA", "qwen3.5-4b": "GDN", "nemotron-nano-4b": "Mamba2",
             "minitron-4b-gqa": "GQA-ctrl", "minitron-4b-mla": "MLA"}
    dfs = []
    for tag, arch in files.items():
        f = f"{D}/results/decode_{tag}.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, on_bad_lines="skip")
        d["arch"] = arch
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    for c in ["energy_per_token_mj", "tokens_per_sec", "seq_len", "batch_size"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    clk = "sm_clock_mhz_target" if "sm_clock_mhz_target" in df.columns else "sm_clock_mhz"
    df["clk"] = pd.to_numeric(df[clk], errors="coerce")
    df = df[df.get("power_cap_w", 700) == 700]
    return df.dropna(subset=["clk", "energy_per_token_mj"])


def fig_prefill_energy_vs_seqlen(pf: pd.DataFrame):
    sub = pf[pf["batch_size"] == 16]
    agg = (sub.groupby(["arch", "seq_len"])["energy_per_token_mj"]
              .median().reset_index())
    valid = [s for s in sorted(agg.seq_len.unique())
             if agg[agg.seq_len == s]["arch"].nunique() >= len(PRIMARY_ARCHS)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arch in PRIMARY_ARCHS:
        g = agg[(agg.arch == arch) & agg.seq_len.isin(valid)].sort_values("seq_len")
        if g.empty:
            continue
        ax.plot(g.seq_len, g.energy_per_token_mj, marker=ARCH_MARKER[arch],
                color=ARCH_COLOR[arch], label=arch, markersize=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    import matplotlib.ticker as mtk
    ax.yaxis.set_major_formatter(mtk.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mtk.FormatStrFormatter("%g"))
    ax.set_xlabel(r"Sequence Length ($N_\mathrm{seq}$)")
    ax.set_ylabel("Prefill Energy / Token (mJ)")
    ax.set_title(r"Prefill Energy vs Sequence Length (BS$=16$, default clock)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    save(fig, "prefill_energy_vs_seqlen.pdf")
    print(agg.pivot_table(index="seq_len", columns="arch",
                          values="energy_per_token_mj").round(2).to_string())


def decode_opt_ept(dec, arch, bs, seq, mode):
    g = dec[(dec.arch == arch) & (dec.batch_size == bs) & (dec.seq_len == seq)]
    if g.empty:
        return None
    med = g.groupby("clk").agg(ept=("energy_per_token_mj", "median"),
                               tps=("tokens_per_sec", "median"))
    if med.empty:
        return None
    base_clk = med.index.max()
    if mode == "pareto5":
        ok = med[med.tps >= 0.95 * med.loc[base_clk, "tps"]]
        med = ok if not ok.empty else med
    return float(med.ept.min())


def fig_total_request_energy(pf: pd.DataFrame, dec: pd.DataFrame):
    batch_sizes = [1, 32]
    pf_ctxs = [4096, 16384, 32768]
    dlens = np.array([256, 512, 1024, 2048, 4096, 8192, 16384, 32768])

    pf_med = (pf.groupby(["arch", "batch_size", "seq_len"])
                ["energy_per_token_mj"].median())

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    for ri, bs in enumerate(batch_sizes):
        for ci, ctx in enumerate(pf_ctxs):
            ax = axes[ri][ci]
            for arch in PRIMARY_ARCHS:
                # prefill ept: exact cell, else nearest measured seq at this bs
                try:
                    pf_ept = pf_med.loc[(arch, bs, ctx)]
                except KeyError:
                    cand = pf_med.loc[arch, bs] if (arch, bs) in pf_med.index.droplevel(2).unique().tolist() else None
                    try:
                        cand = pf_med.xs((arch, bs), level=("arch", "batch_size"))
                        pf_ept = cand.iloc[(cand.index - ctx).map(abs).argsort()[0]]
                    except Exception:
                        continue
                for mode, ls in [("pareto5", "-"), ("min", "--")]:
                    # decode ept at context ~ pf_ctx (replicates original)
                    seqs = sorted(dec[(dec.arch == arch) & (dec.batch_size == bs)]
                                  .seq_len.dropna().unique())
                    if not seqs:
                        continue
                    near = min(seqs, key=lambda s: abs(s - ctx))
                    d_ept = decode_opt_ept(dec, arch, bs, near, mode)
                    if d_ept is None:
                        continue
                    tot = pf_ept * ctx + d_ept * dlens
                    ax.plot(dlens, tot / 1000.0, ls=ls, lw=1.4 if ls == "-" else 0.9,
                            marker=ARCH_MARKER[arch] if ls == "-" else None,
                            markersize=4, color=ARCH_COLOR[arch],
                            label=arch if (ls == "-") else None)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            if ri == 1:
                ax.set_xlabel("Decode output length (tokens)")
            if ci == 0:
                ax.set_ylabel(f"BS={bs}\nTotal request energy (J)")
            if ri == 0:
                ax.set_title(f"Prefill context {ctx//1024}K")
            ax.grid(True, which="both", alpha=0.2)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Total Request Energy = corrected prefill (v2) + decode at "
                 "optimal clock (solid: Pareto-5%, dashed: min-energy)",
                 fontsize=10)
    plt.tight_layout()
    save(fig, "total_request_energy.pdf")


def main():
    pf = load_prefill_v2()
    print(f"prefill v2: {len(pf)} rows, archs={sorted(pf.arch.unique())}, "
          f"bs={sorted(pf.batch_size.unique())}, seq={sorted(pf.seq_len.unique())}")
    dec = load_decode_clock()
    print(f"decode: {len(dec)} rows")
    fig_prefill_energy_vs_seqlen(pf)
    fig_total_request_energy(pf, dec)


if __name__ == "__main__":
    main()
