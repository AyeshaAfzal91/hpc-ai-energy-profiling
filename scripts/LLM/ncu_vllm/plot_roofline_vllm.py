#!/usr/bin/env python3
"""Roofline of one vLLM engine step per model, from run_ncu_vllm.sbatch profiles.

Everything comes from counters of the profiled run, nothing from an assumed
peak or clock:
  FLOPs   = tensor-path ops (BF16/FP16/TF32) x OPS_TO_FLOPS
            + CUDA-core FP32 (fadd + fmul + 2 ffma) + FP16 (2 hadd + 2 hmul + 4 hfma)
  bytes   = DRAM read + write
  time    = gpu__time_duration
  clock   = sm__cycles_elapsed.avg.per_second, per kernel
Per (model, kernel class): AI = sum FLOPs / sum bytes, performance = sum FLOPs /
sum time, marker area = the class's share of the step's GPU time.
Ceilings: DRAM peak bytes/cycle x measured DRAM clock; tensor BF16 peak
ops/cycle x OPS_TO_FLOPS x the median measured SM clock of the phase.

Tensor-path ops include the tile padding the hardware executes, so a batch-1
decode GEMM counts more FLOPs than its matrix-vector product needs.

Run in the vLLM container (pandas/matplotlib):
  apptainer exec ... vllm_26.03.sif python3 plot_roofline_vllm.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/hnvme/workspace/ihpc125h-model/dense")
from plot_style import apply_style, ARCH_COLOR   # the paper's shared CM style

apply_style()

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("NCU_VLLM_RESULTS", os.path.join(HERE, "data"))   # *_raw.csv exports; .ncu-rep in ~/ncu_vllm_results
OUTDIR = os.path.dirname(HERE)            # dense/illusion_revision

MODEL_TO_ARCH = {
    "qwen3-4b": "GQA (Qwen3-4B)",
    "minitron-4b-gqa": "GQA-ctrl (Minitron-4B)",
    "minitron-4b-mla": "MLA (Minitron-4B)",
    "qwen35-4b": "GDN (Qwen3.5-4B)",
    "nemotron-nano-4b": "Mamba2 (Nemotron-Nano)",
}
ARCH_COLORS = {a: ARCH_COLOR[a.split(" (")[0]] for a in MODEL_TO_ARCH.values()}
CLASS_ORDER = ["GEMM", "Attention", "SSM / GDN", "Elementwise", "Other"]
CLASS_SHAPES = {"GEMM": "o", "Attention": "^", "SSM / GDN": "D",
                "Elementwise": "s", "Other": "X"}
CLASS_RULES = [   # first match wins; checked against the demangled kernel name
    ("Attention", r"flash|fmha|sdpa|mla|attn|attention|merge_attn|paged"),
    ("SSM / GDN", r"selective_scan|ssd|chunk_scan|chunk_state|state_passing|"
                  r"chunk_cumsum|bmm_chunk|causal_conv1d|mamba|gated_delta|"
                  r"delta_rule|recurrent|chunk_.*fwd|recompute_w_u|l2norm|gdn"),
    ("GEMM", r"nvjet|gemm|gemv|cutlass|xmma|cublas|splitk|sm90_|matmul|wgmma"),
    ("Elementwise", r"elementwise|vectorized|rms_norm|layer_norm|silu|act_and_mul|"
                    r"rotary|reshape_and_cache|copy|cat|concat|fill|index|"
                    r"add|mul|scale|norm"),
]

# Same ceiling styles as the published roofline (dense/plot_roofline_by_model.py).
CLOCK_STYLE = {
    1980: dict(color="#111111", lw=2.0, ls="-",  alpha=0.85),
    1590: dict(color="#444444", lw=1.2, ls="--", alpha=0.55),
    1185: dict(color="#666666", lw=1.0, ls="--", alpha=0.40),
    780:  dict(color="#888888", lw=0.8, ls="--", alpha=0.30),
    390:  dict(color="#aaaaaa", lw=0.8, ls="--", alpha=0.25),
}

M = {
    "t": "gpu__time_duration.sum",
    "sm_hz": "sm__cycles_elapsed.avg.per_second",
    "dram_hz": "dram__cycles_elapsed.avg.per_second",
    "rd": "dram__bytes_read.sum",
    "wr": "dram__bytes_write.sum",
    "dram_pk": "dram__bytes.sum.peak_sustained",
    "bf16": "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "bf16_pk": "sm__ops_path_tensor_src_bf16_dst_fp32.sum.peak_sustained",
    "fp16": "sm__ops_path_tensor_src_fp16.sum",
    "tf32": "sm__ops_path_tensor_src_tf32_dst_fp32.sum",
    "ffma": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "fadd": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "fmul": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "hfma": "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum",
    "hadd": "smsp__sass_thread_inst_executed_op_hadd_pred_on.sum",
    "hmul": "smsp__sass_thread_inst_executed_op_hmul_pred_on.sum",
}
UNIT_SCALE = {"ns": 1e-9, "us": 1e-6, "usecond": 1e-6, "msecond": 1e-3,
              "ms": 1e-3, "nsecond": 1e-9, "s": 1.0, "second": 1.0,
              "hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9,
              "byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9,
              "byte/cycle": 1.0, "kbyte/cycle": 1e3, "mbyte/cycle": 1e6,
              "": 1.0}


def load(path):
    raw = pd.read_csv(path, header=None, low_memory=False)
    cols, units = raw.iloc[0].tolist(), raw.iloc[1].fillna("").tolist()
    df = raw.iloc[2:].copy()
    df.columns = cols
    out = pd.DataFrame({"name": df["Kernel Name"].astype(str)})
    for k, col in M.items():
        if col not in df.columns:
            out[k] = np.nan
            continue
        u = str(units[cols.index(col)]).strip().lower()
        v = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
        out[k] = v * UNIT_SCALE.get(u, 1.0)
    out = out.fillna({k: 0.0 for k in M if k not in ("dram_pk", "bf16_pk")})
    return out


def classify(name):
    n = name.lower()
    for klass, pat in CLASS_RULES:
        if re.search(pat, n):
            return klass
    return "Other"


def summarise(df, ops_to_flops):
    df = df.copy()
    df["tensor_flops"] = (df.bf16 + df.fp16 + df.tf32) * ops_to_flops
    df["cuda_flops"] = (df.fadd + df.fmul + 2 * df.ffma
                        + 2 * df.hadd + 2 * df.hmul + 4 * df.hfma)
    df["flops"] = df.tensor_flops + df.cuda_flops
    df["bytes"] = df.rd + df.wr
    df["klass"] = df.name.map(classify)
    g = df.groupby("klass").agg(flops=("flops", "sum"), bytes=("bytes", "sum"),
                                t=("t", "sum"), n=("name", "size"))
    g["share"] = g.t / g.t.sum()
    g["ai"] = g.flops / g.bytes.replace(0, np.nan)
    g["perf"] = g.flops / g.t
    return df, g


def main():
    files = sorted(glob.glob(f"{RES}/*_raw.csv"))
    if not files:
        sys.exit(f"no profiles in {RES}")
    runs = {}
    for f in files:
        tag = os.path.basename(f)[:-8]
        m = re.match(r"(.+)_(prefill|decode)_s(\d+)_bs(\d+)$", tag)
        if not m:
            continue
        runs[(m.group(1), m.group(2))] = (int(m.group(3)), int(m.group(4)), load(f))

    # NCU counts one tensor-path op per FLOP: the LM-head GEMV of a Qwen3-4B
    # decode step records 8.0x its 2*151936*2560 useful FLOPs, the factor of
    # its 8-wide N tile.  The aggregated BF16 peak (1,081,344 ops/cycle) is
    # the 2:4-sparse rate, so the dense roof uses half of it.
    ops_to_flops = 1
    any_df = next(iter(runs.values()))[2]
    dense_pk = float(any_df["bf16_pk"].dropna().median()) / 2
    print(f"dense BF16 tensor peak {dense_pk:.0f} FLOP/cycle")

    # Half-width panels in the paper: larger than plot_style's defaults.
    plt.rcParams.update({"font.size": 14, "axes.labelsize": 15,
                         "axes.titlesize": 14, "legend.fontsize": 12,
                         "xtick.labelsize": 13, "ytick.labelsize": 13})
    report = []
    for phase in ("decode", "prefill"):
        keys = [k for k in runs if k[1] == phase]
        if not keys:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        clocks, dram_hz, dram_pk = [], [], []
        for mk in MODEL_TO_ARCH:
            if (mk, phase) not in runs:
                continue
            seq, bs, df = runs[(mk, phase)]
            kd, g = summarise(df, ops_to_flops)
            w = kd.t / kd.t.sum()
            clocks.append(float(np.average(kd.sm_hz, weights=w)))
            dram_hz.append(float(np.average(kd.dram_hz, weights=w)))
            dram_pk.append(float(kd.dram_pk.dropna().median()))
            arch = MODEL_TO_ARCH[mk]
            for klass, r in g.iterrows():
                report.append((phase, arch, klass, r.n, r.share, r.ai, r.perf / 1e12))
                if not (r.ai > 0 and r.perf > 0):
                    continue
                ax.scatter(r.ai, r.perf / 1e12, s=40 + 900 * r.share,
                           c=ARCH_COLORS[arch], marker=CLASS_SHAPES[klass],
                           alpha=0.8, edgecolors="black", linewidths=0.6, zorder=5)
        f_sm = float(np.median(clocks))
        bw = float(np.median(dram_pk)) * float(np.median(dram_hz)) / 1e12   # TB/s
        ai = np.logspace(-2, 4, 400)
        # The driver picks each kernel's clock (heavy GEMMs run lowest), so
        # draw the compute ceiling at every swept SM clock, as the paper's
        # DVFS sweep does, instead of one clock for the whole step.
        for mhz in sorted(CLOCK_STYLE, reverse=True):
            st = CLOCK_STYLE[mhz]
            ax.plot(ai, np.minimum(ai * bw, dense_pk * mhz * 1e6 / 1e12),
                    color=st["color"], lw=st["lw"], ls=st["ls"], alpha=st["alpha"],
                    zorder=3)
        ax._dram_label = f"DRAM {bw:.1f} TB/s"
        ax.set_xscale("log"); ax.set_yscale("log")
        # Literal tick values in cmss10; matplotlib's 10^k labels pull in a
        # second font for the superscript minus.
        lit = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        ax.xaxis.set_major_formatter(lit); ax.yaxis.set_major_formatter(lit)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(1e-2, 1e4); ax.set_ylim(1e-3, 3e3)
        fig.canvas.draw()
        p0 = ax.transData.transform((0.03, 0.03 * bw))
        p1 = ax.transData.transform((3.0, 3.0 * bw))
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.text(0.018, 0.018 * bw / 2.2, ax._dram_label, rotation=ang,
                rotation_mode="anchor", ha="left", va="top",
                fontsize=12, color="#222222")
        ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("Performance (TFLOP/s)")
        ax.grid(True, which="major", alpha=0.25)
        title = (f"Decode step after {int(seq):,} input tokens, BS={bs}" if phase == "decode"
                 else f"Prefill of {int(seq):,} input tokens, BS={bs}")
        ax.set_title(title, fontsize=14)
        archs = [MODEL_TO_ARCH[k[0]] for k in keys]
        l1 = ax.legend(handles=[Line2D([0], [0], marker="o", ls="", ms=10,
                                       markerfacecolor=ARCH_COLORS[a],
                                       markeredgecolor="black", label=a.split(" (")[0])
                                for a in MODEL_TO_ARCH.values() if a in archs],
                       loc="upper left", framealpha=0.9, title=None)
        ax.add_artist(l1)
        l3 = ax.legend(handles=[Line2D([0], [0], color=CLOCK_STYLE[m]["color"],
                                       lw=CLOCK_STYLE[m]["lw"], ls=CLOCK_STYLE[m]["ls"],
                                       alpha=max(CLOCK_STYLE[m]["alpha"], 0.5),
                                       label=f"{m} MHz")
                                for m in sorted(CLOCK_STYLE, reverse=True)],
                       title="SM clock ceiling", loc="center right",
                       framealpha=0.9, fontsize=11, title_fontsize=11)
        ax.add_artist(l3)
        ax.legend(handles=[Line2D([0], [0], marker=CLASS_SHAPES[c], ls="", ms=10,
                                  markerfacecolor="#999999", markeredgecolor="black",
                                  label=c) for c in CLASS_ORDER],
                  loc="lower right", framealpha=0.9)
        fig.tight_layout()
        out = os.path.join(OUTDIR, f"roofline_vllm_{phase}.pdf")
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.replace(".pdf", ".png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"{phase}: SM clock median {f_sm/1e6:.0f} MHz "
              f"(range {min(clocks)/1e6:.0f}-{max(clocks)/1e6:.0f}), DRAM {bw:.2f} TB/s, "
              f"ceilings at {sorted(CLOCK_STYLE)} MHz -> {out}")

    rep = pd.DataFrame(report, columns=["phase", "arch", "class", "kernels",
                                        "time_share", "ai", "tflops"])
    rep.to_csv(os.path.join(HERE, "roofline_vllm_summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
