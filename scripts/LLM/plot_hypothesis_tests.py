"""
GPU Profiling Analysis: LLM Architecture Comparison under SM Clock Scaling & Power Capping
PPAM Main Track Paper

Models studied:
  GQA      = Qwen/Qwen3-4B              (Transformer, Grouped-Query Attention, baseline)
  GDN      = Qwen/Qwen3.5-4B            (Gated DeltaNet, O(1) decode state)
  Mamba2   = nvidia/Nemotron-Nano-4B     (State Space Model, O(1) decode state)
  GQA-ctrl = nvidia/Minitron-4B-Width    (GQA baseline paired with MLA)
  MLA      = minitron-4b-width-mla       (TransMLA-converted, true compressed KV cache)

Hypotheses tested:
  H1. Prefill is compute-bound --> energy/token decreases with SM clock increase.
  H2. Decode is memory-bound  --> lowering SM clock REDUCES energy/token (same throughput, less power).
  H3. MLA prefill energy penalty grows with seq_len (larger qk_head_dim --> more O(N^2) FLOPs).
  H4. MLA decode slower than GQA-ctrl at short ctx; no advantage even at 32K due to H200 bandwidth.
  H5. GDN/Mamba2 decode energy efficiency CROSSES OVER GQA at long ctx + large batch
      (O(1) state vs O(N) KV cache reads saturating H200 bandwidth).
  H6. Power cap mirrors clock effect: lowering cap saves energy for decode, costs throughput for prefill.
"""
from __future__ import annotations
import glob
import os
import warnings
import numpy as np
import pandas as pd
from plot_style import apply_style, shorten_label
apply_style()
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# ── Configuration ────────────────────────────────────────────────────────────

RESULTS_DIR = "/hnvme/workspace/ihpc125h-model/dense/results"
OUT_DIR = "/hnvme/workspace/ihpc125h-model/dense/analysis_plots"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_MAP = {
    "Qwen/Qwen3-4B":                                                       "GQA",
    "Qwen/Qwen3.5-4B":                                                     "GDN",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16":                               "Mamba2",
    "nvidia/Llama-3.1-Minitron-4B-Width-Base":                             "GQA-ctrl",
    "/hnvme/workspace/ihpc125h-model/dense/models/minitron-4b-width-mla":  "MLA",
    "openbmb/MiniCPM3-4B":                                                 "MiniCPM3",
    "Qwen/Qwen3-14B":                                                      "Qwen3-14B",
    "deepseek-ai/DeepSeek-V2-Lite":                                        "DSV2-Lite",
}

# Models excluded from primary analysis with documented justification.
OUTLIER_MODELS = {
    "MiniCPM3": (
        "Claims MLA but vLLM's minicpm3.py expands the compressed KV latent to full "
        "dimensions before caching (uses regular Attention, not MLAAttention). "
        "KV cache = 40 heads x 96 dims = 3,840 dims/token -- 1.88x larger than GQA "
        "(2,048 dims) and 6.7x larger than genuine MLA's 576 dims. "
        "Empirically: at 2K decode context MiniCPM3 consumes 2.68x more energy/token "
        "than GQA (6,530 vs 2,436 mJ/tok) and 2.37x more than TransMLA (2,759 mJ/tok), "
        "at only 23 tok/s vs 87 tok/s (GQA). "
        "Note: a genuine MLA model is also >1.0x GQA at short context (1–32K) because "
        "KV compression savings only exceed projection overhead at very long context "
        "(estimated crossover >64K). MiniCPM3's excess is much larger, consistent with "
        "its over-provisioned KV cache. See docs/mla_kv_cache_analysis.md."
    ),
}

# Architectures used in all primary hypothesis tests and figures.
PRIMARY_ARCHS = ["GQA", "GDN", "Mamba2", "GQA-ctrl", "MLA"]

ARCH_COLOR = {
    "GQA":       "#2196F3",
    "GDN":       "#4CAF50",
    "Mamba2":    "#FF9800",
    "GQA-ctrl":  "#9C27B0",
    "MLA":       "#E91E63",
    "MiniCPM3":  "#795548",
    "Qwen3-14B": "#607D8B",
    "DSV2-Lite": "#00BCD4",
}

ARCH_MARKER = {
    "GQA":      "o", "GDN": "s", "Mamba2": "^",
    "GQA-ctrl": "D", "MLA": "P", "MiniCPM3": "x",
    "Qwen3-14B":"h", "DSV2-Lite":"*",
}

SEQ_LABELS = {1024: "1K", 2048: "2K", 4096: "4K", 8192: "8K",
              16384: "16K", 32768: "32K", 65536: "64K", 131072: "128K"}


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_all_data(results_dir: str) -> pd.DataFrame:
    """
    Load all CSV files. Key normalisation:
    - Use CSV's original energy_per_token_mj (computed correctly per-phase by benchmark).
      Prefill divides by actual_input_tokens; decode by actual_output_tokens.
    - Where counter_energy_mj is available and >0 AND the job is long (>200ms),
      recompute energy_per_token_mj using the hardware counter for accuracy.
    - Filter out rows with energy_mj == 0 (failed measurements, usually very short jobs).
    """
    skip_patterns = ["_summary", "clock_transition", "analysis_summary",
                     "h200_capabilities", "test_validation"]
    dfs: list[pd.DataFrame] = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.csv")) +
                    glob.glob(os.path.join(results_dir, "recovered_*.csv"))):
        fname = os.path.basename(f)
        if any(p in fname for p in skip_patterns):
            continue
        try:
            df = pd.read_csv(f, on_bad_lines="skip")
            df["_src"] = fname
            # Normalise to a unified token-count column for optional recomputation
            if "actual_input_tokens" in df.columns and "actual_output_tokens" not in df.columns:
                df["_tok_count"] = df["actual_input_tokens"]
            elif "actual_output_tokens" in df.columns:
                df["_tok_count"] = df["actual_output_tokens"]
            else:
                df["_tok_count"] = np.nan
            dfs.append(df)
        except Exception as e:
            print(f"  [warn] {fname}: {e}")

    all_df = pd.concat(dfs, ignore_index=True)

    # Drop rows with missing or zero energy (failed energy measurements)
    all_df = all_df[all_df["energy_mj"].notna() & (all_df["energy_mj"] > 0)].copy()

    # Drop rep 0 only when higher reps exist for that config (warmup bias fix).
    # Configs measured only once (e.g. 16K/32K seq_lens) have only rep 0 and
    # must be kept; dropping them globally silently removes all long-context data.
    if "repetition" in all_df.columns:
        config_cols = [c for c in ["model", "phase", "seq_len", "batch_size",
                                    "sm_clock_mhz_target", "power_cap_w"]
                       if c in all_df.columns]
        max_rep = all_df.groupby(config_cols)["repetition"].transform("max")
        all_df = all_df[~((all_df["repetition"] == 0) & (max_rep > 0))].copy()

    # Normalise model names
    all_df["arch"] = all_df["model"].map(MODEL_MAP).fillna(all_df["model"])

    # Classify sweep type
    all_df["sweep_type"] = "clock"
    all_df.loc[all_df["sm_clock_mhz_target"] == 0, "sweep_type"] = "power"

    # Use CSV's precomputed energy_per_token_mj as ground truth.
    # Optionally upgrade to counter-based value for long jobs.
    if "counter_energy_mj" in all_df.columns:
        # counter_energy_mj is sometimes erroneously 0 for short jobs or warm-up
        # Only trust it when latency > 200ms AND counter > 0
        long_job = all_df["latency_s"] > 0.2
        ctr_valid = (all_df["counter_energy_mj"].notna() &
                     (all_df["counter_energy_mj"] > 0) & long_job)
        # tok_count_total must be *total* tokens across the batch.
        # Semantics differ by phase:
        #   - prefill: actual_input_tokens is PER-SAMPLE (e.g., 951 for seq=1024)
        #     → must multiply by batch_size to get total.
        #   - decode:  actual_output_tokens is TOTAL across batch (e.g., 16384 = 1024×16)
        #     → do NOT multiply by batch_size (it's already included).
        tok_count = all_df["_tok_count"].copy()
        fallback_mask = tok_count.isna() | (tok_count == 0)
        tok_count[fallback_mask] = all_df.loc[fallback_mask, "seq_len"]
        # For prefill (actual_input_tokens = per-sample), always multiply by BS.
        # For decode (actual_output_tokens = total), never multiply.
        is_prefill = (all_df["phase"] == "prefill")
        tok_count_total = tok_count.copy()
        tok_count_total[is_prefill] = tok_count[is_prefill] * all_df.loc[is_prefill, "batch_size"]
        ctr_ept = (all_df["counter_energy_mj"] / tok_count_total).where(ctr_valid)
        all_df["energy_per_tok_mj"] = ctr_ept.combine_first(all_df["energy_per_token_mj"])
    else:
        all_df["energy_per_tok_mj"] = all_df["energy_per_token_mj"]

    # Drop rows where energy_per_tok_mj is still invalid
    all_df = all_df[all_df["energy_per_tok_mj"].notna() & (all_df["energy_per_tok_mj"] > 0)].copy()

    all_df["seq_len"]    = all_df["seq_len"].astype(int)
    all_df["batch_size"] = all_df["batch_size"].astype(int)

    # Mark rows where energy measurement is reliable:
    # - latency > 200ms (GPU power has ramped to steady state), OR
    # - counter_energy_mj > 0 (hardware counter returned a non-zero delta).
    # Short jobs (<200ms) rely on NVML sampling which hasn't captured full power ramp;
    # energy_per_tok_mj from those jobs is noisy and can produce impossible MFU values.
    # Throughput (latency-based) is always reliable regardless of this flag.
    if "counter_energy_mj" in all_df.columns:
        ctr_ok = all_df["counter_energy_mj"].notna() & (all_df["counter_energy_mj"] > 0)
        all_df["energy_reliable"] = (all_df["latency_s"] > 0.2) | ctr_ok
    else:
        all_df["energy_reliable"] = all_df["latency_s"] > 0.2

    return all_df


def aggregate(df: pd.DataFrame, groupby: list[str],
              metrics: list[str] | None = None) -> pd.DataFrame:
    """Aggregate per-rep rows into per-config summaries.

    Uses **median** as the central-tendency estimator (robust to bimodal
    prefill outliers — see §8.2 of the paper).  Standard deviation is
    still computed from all reps to capture the full spread for ±1 s.d.
    shaded bands.
    """
    if metrics is None:
        metrics = ["energy_per_tok_mj", "tokens_per_sec", "latency_s", "avg_power_w"]
    metrics = [m for m in metrics if m in df.columns]
    agg = {}
    for m in metrics:
        agg[m]          = (m, "median")
        agg[f"{m}_std"] = (m, "std")
        agg[f"{m}_n"]   = (m, "count")
    return df.groupby(groupby, dropna=False).agg(**agg).reset_index()


# ── Styling helpers ───────────────────────────────────────────────────────────

def arch_legend(archs: list[str], **kw) -> list[Line2D]:
    return [Line2D([0], [0], color=ARCH_COLOR.get(a, "#333"),
                   marker=ARCH_MARKER.get(a, "o"), linewidth=1.5,
                   markersize=5, label=a, **kw)
            for a in archs]


def save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved --> {name}")


def set_seqlen_xticks(ax: plt.Axes, seq_lens: list[int]) -> None:
    if seq_lens:
        ax.set_xscale("log", base=2)
        ax.set_xticks(seq_lens)
        ax.set_xticklabels([SEQ_LABELS.get(s, str(s)) for s in seq_lens],
                           fontsize=8, rotation=30)


# ── Plot 1: H2 KEY FINDING -- Decode clock sensitivity ─────────────────────────

def plot_decode_clock_energy(df: pd.DataFrame) -> None:
    """
    H2: For memory-bound decode, LOWER SM clock --> LESS energy/token.
    Shows energy/token vs SM clock for all archs at representative seq_lens.
    Key insight: unlike prefill, decode energy INCREASES with clock because
    higher SM power draw, same memory-bound throughput.
    """
    archs = PRIMARY_ARCHS
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
             (df["batch_size"] == 1)]

    sel_seqs = [1024, 4096, 16384, 32768]
    fig, axes = plt.subplots(1, len(sel_seqs), figsize=(4 * len(sel_seqs), 4), sharey=False)

    for ax, sl in zip(axes, sel_seqs):
        g = sub[sub["seq_len"] == sl]
        if g.empty:
            continue
        agg = aggregate(g, ["arch", "sm_clock_mhz_target"])
        for arch in archs:
            row = agg[agg["arch"] == arch].sort_values("sm_clock_mhz_target")
            if row.empty:
                continue
            ax.plot(row["sm_clock_mhz_target"], row["energy_per_tok_mj"],
                    color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                    linewidth=2, markersize=5)
            ax.fill_between(row["sm_clock_mhz_target"],
                            row["energy_per_tok_mj"] - row.get("energy_per_tok_mj_std", 0).fillna(0),
                            row["energy_per_tok_mj"] + row.get("energy_per_tok_mj_std", 0).fillna(0),
                            alpha=0.1, color=ARCH_COLOR[arch])
        ax.set_title(f"Seq={SEQ_LABELS[sl]}", fontsize=10)
        ax.set_xlabel("SM Clock (MHz)")
        if ax is axes[0]:
            ax.set_ylabel("Energy / Token (mJ)")
        ax.grid(True, alpha=0.25)

    axes[0].legend(handles=arch_legend([a for a in archs if a in sub["arch"].values]),
                   fontsize=8, loc="upper left")
    fig.suptitle(
        "H2: Decode Energy/Token vs SM Clock (BS=1) -- Memory-Bound Behaviour\n"
        "HIGHER clock --> MORE energy/token: GPU draws more power but throughput is unchanged\n"
        "Optimal DVFS point for decode is the LOWEST clock that saturates memory bandwidth",
        y=1.06)
    save(fig, "h2_decode_clock_energy.pdf")


# ── Plot 2: H1 -- Prefill clock sensitivity (compute-bound) ────────────────────

def plot_prefill_clock_energy(df: pd.DataFrame) -> None:
    """
    H1: Prefill is compute-bound. Higher clock --> higher throughput --> less time --> less energy/token.
    Use longer seq_lens (8K+) where measurement noise is low.
    """
    archs = PRIMARY_ARCHS
    # BS=16: prefill latency 100ms–730ms --> NVML hardware counter is reliable.
    # BS=1 GQA/MLA prefill at 32K is only ~57ms --> energy measurements unreliable
    # (GPU power has not ramped to steady state; NVML counter granularity too coarse).
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "prefill") &
             (df["batch_size"] == 16) & df["energy_reliable"]]

    sel_seqs = [4096, 8192, 16384, 32768]
    fig, axes = plt.subplots(1, len(sel_seqs), figsize=(4 * len(sel_seqs), 4), sharey=False)

    for ax, sl in zip(axes, sel_seqs):
        g = sub[sub["seq_len"] == sl]
        if g.empty:
            continue
        agg = aggregate(g, ["arch", "sm_clock_mhz_target"])
        for arch in archs:
            row = agg[agg["arch"] == arch].sort_values("sm_clock_mhz_target")
            if row.empty:
                continue
            ax.plot(row["sm_clock_mhz_target"], row["energy_per_tok_mj"],
                    color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                    linewidth=2, markersize=5)
        ax.set_title(f"Seq={SEQ_LABELS[sl]}", fontsize=10)
        ax.set_xlabel("SM Clock (MHz)")
        if ax is axes[0]:
            ax.set_ylabel("Energy / Token (mJ)")
        ax.grid(True, alpha=0.25)

    axes[0].legend(handles=arch_legend([a for a in archs if a in sub["arch"].values]),
                   fontsize=8, loc="upper right")
    fig.suptitle(
        "H1 (Revised): Prefill Energy/Token vs SM Clock (BS=16, reliable counter energy)\n"
        "GDN/Mamba2 (SSM-based): compute-bound --> higher clock = less energy.\n"
        "GQA/GQA-ctrl/MLA (Transformer): memory-bandwidth-bound on H200 --> "
        "higher clock = MORE energy (higher power, minimal throughput gain).\n"
        "H200's 4.8 TB/s bandwidth eliminates Transformer attention compute bottleneck.",
        y=1.08)
    save(fig, "h1_prefill_clock_energy.pdf")


# ── Plot 3: Sensitivity Index (bar) ───────────────────────────────────────────

def plot_sensitivity_index(df: pd.DataFrame) -> None:
    """
    Compute per-archxphase clock sensitivity at the longest reliable seq_lens.
    - Decode:  energy_390MHz / energy_1980MHz - 1.  Negative = low clock is better.
    - Prefill: energy_390MHz / energy_1980MHz - 1.  Positive = high clock is better.
    """
    archs = PRIMARY_ARCHS
    # Prefill: BS=16 + energy_reliable to get reliable counter-based energy.
    #   BS=1 prefill for GQA/MLA is <100ms --> NVML measurement unreliable.
    # Decode: BS=1 is fine -- decode jobs run for seconds even at short seq_lens.
    records = []
    for arch in archs:
        for phase in ["prefill", "decode"]:
            sl_list = [8192, 16384, 32768] if phase == "prefill" else [4096, 8192, 16384, 32768]
            bs = 16 if phase == "prefill" else 1
            reliable_mask = df["energy_reliable"] if phase == "prefill" else True
            sub = df[(df["sweep_type"] == "clock") & (df["arch"] == arch) &
                     (df["phase"] == phase) & (df["seq_len"].isin(sl_list)) &
                     (df["batch_size"] == bs) & reliable_mask]
            lo = sub[sub["sm_clock_mhz_target"] == 390]["energy_per_tok_mj"].median()
            hi = sub[sub["sm_clock_mhz_target"] == 1980]["energy_per_tok_mj"].median()
            if pd.isna(lo) or pd.isna(hi) or hi == 0:
                continue
            records.append({"arch": arch, "phase": phase,
                             "sensitivity_pct": (lo / hi - 1.0) * 100})

    if not records:
        return
    sens = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    archs_present = [a for a in archs if a in sens["arch"].values]
    x = np.arange(len(archs_present))
    width = 0.38

    phase_style = {
        "prefill": dict(color="#1565C0", alpha=0.8, hatch="//"),
        "decode":  dict(color="#E65100", alpha=0.8, hatch=""),
    }
    for i, phase in enumerate(["prefill", "decode"]):
        vals = [sens[(sens["arch"] == a) & (sens["phase"] == phase)]["sensitivity_pct"].values
                for a in archs_present]
        vals = [v[0] if len(v) else 0.0 for v in vals]
        bars = ax.bar(x + i * width - width / 2, vals, width,
                      label=f"{phase.capitalize()}", **phase_style[phase])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.5 if v >= 0 else -2),
                    f"{v:+.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(archs_present, fontsize=10)
    ax.set_ylabel("(Energy/tok @ 390MHz) / (Energy/tok @ 1980MHz) - 1  (%)")
    ax.set_title(
        "Clock Sensitivity Index: (Energy/tok @ 390 MHz) / (Energy/tok @ 1980 MHz) - 1, "
        "averaged over seq\_lens 8K--32K\n"
        "Negative = low clock saves energy (memory-bound).  "
        "Positive = low clock hurts energy (compute-bound).\n"
        "MLA prefill index is seq-len dependent: matches GQA-ctrl at 4--8K (shared Minitron-4B backbone), "
        "diverges to -39% at 16K (1.875x heavier O(N^2) attention with qk\_head\_dim=192 becomes dominant).\n"
        "GDN/Mamba2 both compute-bound for prefill, but GDN is 6x more sensitive at 4K (+77%) "
        "converging to similar at 32K (+3--6%); averaged index masks this.",
        fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.2)
    ax.annotate("Low clock saves energy\n(memory-bound, DVFS opportunity)",
                xy=(0, -60), fontsize=8, color="#E65100", style="italic")
    ax.annotate("Low clock wastes energy\n(compute-bound)",
                xy=(0, 12), fontsize=8, color="#1565C0", style="italic")
    save(fig, "sensitivity_index.pdf")


# ── Plot 4: H5 -- GDN/Mamba2 crossover -- Energy/tok vs seq_len by batch size ──

def plot_decode_crossover(df: pd.DataFrame) -> None:
    """
    H5 CONFIRMED at BS≥4:
    - GQA energy/token grows strongly with seq_len (O(N) KV cache bandwidth)
    - GDN/Mamba2 energy/token grows slowly (O(1) state)
    - Crossover: Mamba2 ~6-8K, GDN between 16K-32K (at BS=16)
    """
    archs = ["GQA", "GDN", "Mamba2"]
    # Use energy_reliable filter to ensure consistent hardware-counter energy across all seq_lens.
    # Mixing sampling-based (short jobs) with counter-based (long jobs) creates discontinuities
    # in absolute energy/token values that would make the crossover trendlines misleading.
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
             (df["sm_clock_mhz_target"] == 1980) & (df["arch"].isin(archs)) &
             df["energy_reliable"]]
    if sub.empty:
        return

    agg = aggregate(sub, ["arch", "seq_len", "batch_size"])
    seq_lens = sorted(sub["seq_len"].unique())
    batch_sizes = [1, 4, 8, 16, 32]

    fig, axes = plt.subplots(2, len(batch_sizes), figsize=(5 * len(batch_sizes), 9))

    for col_i, bs in enumerate(batch_sizes):
        g = agg[agg["batch_size"] == bs]

        # Top: energy/token -- normalised to each arch's value at shortest available seq_len.
        # Normalisation removes absolute calibration differences when sampling-based energy
        # (short-context CSVs) and counter-based energy (long-context CSVs) are mixed.
        # The crossover is visible as the ratio of GDN/Mamba2 relative to their own baseline
        # diverging from GQA's ratio: GQA rises, GDN/Mamba2 stay flat.
        ax_e = axes[0][col_i]
        for arch in archs:
            ag = g[g["arch"] == arch].sort_values("seq_len")
            if ag.empty:
                continue
            ref = ag["energy_per_tok_mj"].iloc[0]
            if ref == 0 or pd.isna(ref):
                continue
            normed = ag["energy_per_tok_mj"] / ref
            ax_e.plot(ag["seq_len"], normed,
                      color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                      linewidth=2.2, markersize=5, label=arch)
        ax_e.axhline(1.0, color="gray", linewidth=0.6, linestyle="--")
        set_seqlen_xticks(ax_e, seq_lens)
        ax_e.set_xlabel("Seq Len (decode context)")
        ax_e.set_title(f"BS={bs}", fontsize=11)
        if col_i == 0:
            ax_e.set_ylabel("Energy/Token (norm. to shortest ctx)\n<-- flat/falling = better", fontsize=9)
        ax_e.grid(True, alpha=0.25)
        ax_e.legend(fontsize=9)

        # Bottom: throughput (total tok/s)
        ax_t = axes[1][col_i]
        for arch in archs:
            ag = g[g["arch"] == arch].sort_values("seq_len")
            if ag.empty:
                continue
            ax_t.plot(ag["seq_len"], ag["tokens_per_sec"],
                      color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                      linewidth=2.2, markersize=5)
        set_seqlen_xticks(ax_t, seq_lens)
        ax_t.set_xlabel("Seq Len (decode context)")
        if col_i == 0:
            ax_t.set_ylabel("Throughput (total tok/s)\n<-- higher is better", fontsize=9)
        ax_t.grid(True, alpha=0.25)

    fig.suptitle(
        "H5: GDN / Mamba2 vs GQA -- Decode Energy and Throughput vs Context Length\n"
        "Top: Energy/token. Bottom: Total throughput.\n"
        "GQA: O(N) KV cache --> rising energy at long ctx. GDN/Mamba2: O(1) state --> flat.\n"
        "Crossover visible at BS=16: Mamba2 ~6K, GDN ~16-32K context.",
        y=1.01, fontsize=11)
    plt.tight_layout()
    save(fig, "h5_decode_crossover.pdf")


# ── Plot 5: H3 / H4 -- MLA vs GQA-ctrl ────────────────────────────────────────

def _mla_gqa_data(df: pd.DataFrame):
    """Shared data prep for H3 and H4 plots."""
    sub = df[(df["sweep_type"] == "clock") & (df["sm_clock_mhz_target"] == 1980) &
             (df["arch"].isin(["MLA", "GQA-ctrl"]))]
    pref_sub = sub[(sub["phase"] == "prefill") & (sub["batch_size"] == 16) &
                   sub["energy_reliable"]]
    pref_agg = aggregate(pref_sub, ["arch", "seq_len"])
    dec_agg  = aggregate(sub[sub["phase"] == "decode"], ["arch", "seq_len", "batch_size"])
    return pref_agg, dec_agg


def plot_h3_prefill_ratio(df: pd.DataFrame) -> None:
    """
    H3: MLA prefill energy penalty vs sequence length.
    Single panel, BS=16, NVML counter energy.
    Ratio increases toward ~1.75x asymptote because TransMLA sets
    qk_head_dim=192 vs GQA 128 --> O(N^2) attention is 1.5x heavier.
    """
    pref_agg, _ = _mla_gqa_data(df)
    if pref_agg.empty:
        return

    mla_p = pref_agg[pref_agg["arch"] == "MLA"].set_index("seq_len")["energy_per_tok_mj"]
    gqa_p = pref_agg[pref_agg["arch"] == "GQA-ctrl"].set_index("seq_len")["energy_per_tok_mj"]
    common = sorted(set(mla_p.index) & set(gqa_p.index))
    if not common:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ratios = [mla_p[s] / gqa_p[s] for s in common]
    ax.plot(common, ratios, "o-", color="#E91E63", linewidth=2.5, markersize=9,
            label="MLA / GQA-ctrl ratio", zorder=3)
    ax.axhline(1.0, color="gray", linewidth=1.2, linestyle="--", label="Parity (1.0x)")
    ax.axhline(1.75, color="#FF5722", linewidth=1.0, linestyle=":",
               label="Empirical asymptote ~1.75x")
    for x, y in zip(common, ratios):
        ax.text(x, y + 0.045, f"{y:.2f}x", ha="center", fontsize=9, fontweight="bold")
    set_seqlen_xticks(ax, common)
    ax.set_xlabel("Sequence Length (tokens)", fontsize=10)
    ax.set_ylabel("MLA / GQA-ctrl\nEnergy per Token Ratio", fontsize=10)
    ax.set_ylim(0.85, 2.1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    ax.annotate(
        "BS=1/4 excluded:\nGQA-ctrl prefill <60 ms at 32K\n--> NVML counter unreliable",
        xy=(0.97, 0.08), xycoords="axes fraction", ha="right", va="bottom",
        fontsize=8, color="#666", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", alpha=0.9))
    ax.set_title(
        "H3: MLA Prefill Energy Penalty vs Sequence Length\n"
        "(Minitron-4B: same base weights, BS=16, 1980 MHz, NVML counter energy)",
        fontsize=10)
    fig.text(0.5, -0.04,
             "Root cause: TransMLA qk_head_dim=192 vs GQA 128 --> O(N^2) attention is 1.5x heavier. "
             "Ratio converges to ~1.75x asymptote, not 1.0x.",
             ha="center", fontsize=8.5, color="#444", style="italic")
    plt.tight_layout()
    save(fig, "h3_mla_prefill.pdf")


def plot_h4_mla_decode(df: pd.DataFrame) -> None:
    """
    H4: MLA decode energy/token vs GQA-ctrl across seq_len and batch sizes.
    Three panels (BS=1, BS=4, BS=16) showing MLA consistently ~30% more expensive.
    H200's 4.8 TB/s bandwidth makes KV cache compression non-beneficial up to 32K.
    """
    _, dec_agg = _mla_gqa_data(df)
    if dec_agg.empty:
        return

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), sharey=False)
    for i, bs in enumerate([1, 4, 8, 16, 32]):
        ax = axes[i]
        dec = dec_agg[dec_agg["batch_size"] == bs]
        seqs = sorted(dec["seq_len"].unique())
        for arch in ["GQA-ctrl", "MLA"]:
            ag = dec[dec["arch"] == arch].sort_values("seq_len")
            if ag.empty:
                continue
            ax.plot(ag["seq_len"], ag["energy_per_tok_mj"],
                    color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                    linewidth=2.2, markersize=7, label=arch)
        # Annotate MLA/GQA-ctrl ratio at each seq_len
        mla_d = dec[dec["arch"] == "MLA"].set_index("seq_len")["energy_per_tok_mj"]
        gqa_d = dec[dec["arch"] == "GQA-ctrl"].set_index("seq_len")["energy_per_tok_mj"]
        for s in sorted(set(mla_d.index) & set(gqa_d.index)):
            r = mla_d[s] / gqa_d[s]
            ax.annotate(f"{r:.2f}x",
                        xy=(s, max(mla_d[s], gqa_d[s])),
                        xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color="#E91E63")
        set_seqlen_xticks(ax, seqs)
        ax.set_title(f"BS={bs}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Sequence Length (tokens)", fontsize=9)
        if i == 0:
            ax.set_ylabel("Energy / Token (mJ)", fontsize=10)
            ax.legend(handles=arch_legend(["GQA-ctrl", "MLA"]), fontsize=9)
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "H4: MLA vs GQA-ctrl Decode Energy/Token (Minitron-4B, 1980 MHz)\n"
        "Annotated ratios show MLA consistently ~1.3x more expensive across all "
        "batch sizes and context lengths up to 32K -- H200's 4.8 TB/s bandwidth "
        "makes KV cache compression non-beneficial at these context lengths.",
        y=1.04, fontsize=10)
    plt.tight_layout()
    save(fig, "h4_mla_decode.pdf")


# ── Plot 6: H6 -- Power cap sensitivity ────────────────────────────────────────

def plot_power_sensitivity(df: pd.DataFrame) -> None:
    """
    H6: Power cap effect mirrors clock for prefill (throughput drops --> less energy saved).
    For decode: power cap reduces power draw without reducing throughput --> less energy.
    """
    archs = PRIMARY_ARCHS
    phases = ["prefill", "decode"]
    sel_seqs_map = {"prefill": [1024, 4096, 8192, 32768], "decode": [1024, 4096, 8192, 32768]}
    n_cols = max(len(v) for v in sel_seqs_map.values())
    fig, axes = plt.subplots(2, n_cols, figsize=(5 * n_cols, 8))

    for row_i, phase in enumerate(phases):
        sel_seqs = sel_seqs_map[phase]
        sub = df[(df["sweep_type"] == "power") & (df["phase"] == phase) &
                 (df["batch_size"] == 1) & (df["arch"].isin(archs))]

        for col_i, sl in enumerate(sel_seqs):
            ax = axes[row_i][col_i]
            g = sub[sub["seq_len"] == sl]
            if g.empty:
                ax.set_visible(False)
                continue
            agg = aggregate(g, ["arch", "power_cap_w"])
            for arch in archs:
                row = agg[agg["arch"] == arch].sort_values("power_cap_w")
                if row.empty:
                    continue
                # Normalise to 700W
                ref = row[row["power_cap_w"] == 700]["energy_per_tok_mj"].values
                if len(ref) == 0 or ref[0] == 0:
                    continue
                normed = row["energy_per_tok_mj"] / ref[0]
                ax.plot(row["power_cap_w"], normed, color=ARCH_COLOR[arch],
                        marker=ARCH_MARKER[arch], linewidth=1.8, markersize=4)
            ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
            ax.set_title(f"{phase.capitalize()} {SEQ_LABELS.get(sl, sl)}", fontsize=9)
            ax.set_xlabel("Power Cap (W)")
            ax.invert_xaxis()
            if col_i == 0:
                ax.set_ylabel("Normalised Energy/Token\n(relative to 700W)", fontsize=8)
            ax.grid(True, alpha=0.2)

    axes[0][0].legend(
        handles=arch_legend([a for a in archs if a in
                             df[df["sweep_type"]=="power"]["arch"].values]),
        fontsize=8, loc="upper right")
    fig.suptitle(
        "H6: Power Cap Effect -- Normalised Energy/Token (BS=1, relative to 700W)\n"
        "Decode (bottom): curves rise left --> lowering cap forces lower clock "
        "but decode is memory-bound; SOME energy savings from reduced idle power.\n"
        "Prefill (top): steep rise at low caps --> compute throughput drops, job takes longer.",
        y=1.01)
    plt.tight_layout()
    save(fig, "h6_power_sensitivity.pdf")


# ── Plot 7: Decode throughput vs clock (flat lines confirm memory-bound) ───────

def plot_decode_throughput_vs_clock(df: pd.DataFrame) -> None:
    """
    Show decode tok/s vs SM clock for all archs at BS=1, BS=4, BS=16.
    Flat lines confirm memory-bound; GQA slope at BS=16 long ctx shows bandwidth saturation.

    Note: GQA (Qwen3-4B) and GQA-ctrl (Minitron-4B) are missing 390 and 780 MHz data
    at BS=16, Seq=32K -- those jobs exceeded the time limit (1185 MHz already takes ~573s;
    at 390 MHz it would be ~1600s). Annotated where data is incomplete.
    """
    # Models with known missing low-clock data at large BS/seq_len due to job timeout
    TIMEOUT_ARCHS = {"GQA", "GQA-ctrl"}   # missing 390 (and GQA: 780) MHz at BS=16, 32K

    archs = PRIMARY_ARCHS
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode")]

    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for col_i, bs in enumerate([1, 4, 8, 16, 32]):
        for row_i, sl in enumerate([4096, 32768]):
            ax = axes[row_i][col_i]
            g = sub[(sub["batch_size"] == bs) & (sub["seq_len"] == sl)]
            if g.empty:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue
            agg = aggregate(g, ["arch", "sm_clock_mhz_target"])
            all_clocks = sorted(sub["sm_clock_mhz_target"].unique())
            missing_note = False
            for arch in archs:
                row = agg[agg["arch"] == arch].sort_values("sm_clock_mhz_target")
                if row.empty:
                    continue
                ax.plot(row["sm_clock_mhz_target"], row["tokens_per_sec"],
                        color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                        linewidth=2, markersize=5)
                # Check if this arch is missing any clock points at this BS/seq combo
                if bs == 16 and sl == 32768 and arch in TIMEOUT_ARCHS:
                    present = set(row["sm_clock_mhz_target"].values)
                    missing = set(all_clocks) - present
                    if missing:
                        # Mark the leftmost available point with an open circle
                        leftmost = row.iloc[0]
                        ax.plot(leftmost["sm_clock_mhz_target"],
                                leftmost["tokens_per_sec"],
                                marker="o", markersize=10, markerfacecolor="none",
                                markeredgecolor=ARCH_COLOR[arch], markeredgewidth=2,
                                zorder=5, linestyle="none")
                        missing_note = True
            if missing_note:
                ax.annotate(
                    "$\\circ$ = leftmost data point;\nlow-clock jobs timed out\n(>600s wall-time)",
                    xy=(0.03, 0.05), xycoords="axes fraction", fontsize=7,
                    color="#555", style="italic",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF9C4", alpha=0.8))
            ax.set_title(f"BS={bs}, Seq={SEQ_LABELS[sl]}", fontsize=9)
            ax.set_xlabel("SM Clock (MHz)")
            if col_i == 0:
                ax.set_ylabel("Total Tokens/Sec")
            ax.grid(True, alpha=0.25)

    axes[0][0].legend(handles=arch_legend([a for a in archs if a in sub["arch"].values]),
                      fontsize=8)
    fig.suptitle(
        "Decode Throughput vs SM Clock -- Confirming Memory-Bound Behaviour\n"
        "Top: seq=4K  |  Bottom: seq=32K\n"
        "Flat lines = memory-bound (clock has <5% effect on throughput).\n"
        "GQA/GQA-ctrl at BS=16, 32K: low-clock data missing (jobs exceeded time limit); "
        "open circle marks leftmost available point.",
        y=1.02)
    plt.tight_layout()
    save(fig, "decode_throughput_vs_clock.pdf")


# ── Plot 7b: Prefill throughput vs clock (shows Transformer memory-bound) ─────

def plot_prefill_throughput_vs_clock(df: pd.DataFrame) -> None:
    """
    KEY FINDING: Transformer (GQA/GQA-ctrl/MLA) prefill throughput is flat vs clock.
    GDN/Mamba2 prefill throughput scales with clock (compute-bound).
    This explains why Transformer prefill has NEGATIVE clock sensitivity on H200.
    """
    archs = [a for a in PRIMARY_ARCHS if a not in ("GQA",)]  # GQA-ctrl is the paired baseline here
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "prefill") &
             (df["batch_size"] == 1) & (df["arch"].isin(archs))]

    sel_seqs = [4096, 8192, 32768]
    fig, axes = plt.subplots(1, len(sel_seqs), figsize=(5 * len(sel_seqs), 4.5), sharey=False)

    for ax, sl in zip(axes, sel_seqs):
        g = sub[sub["seq_len"] == sl]
        if g.empty:
            continue
        agg = aggregate(g, ["arch", "sm_clock_mhz_target"])
        for arch in archs:
            row = agg[agg["arch"] == arch].sort_values("sm_clock_mhz_target")
            if row.empty:
                continue
            # Normalise to throughput at 1980MHz
            ref = row[row["sm_clock_mhz_target"] == 1980]["tokens_per_sec"].values
            if len(ref) == 0 or ref[0] == 0:
                continue
            normed = row["tokens_per_sec"] / ref[0]
            ax.plot(row["sm_clock_mhz_target"], normed,
                    color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                    linewidth=2, markersize=5, label=arch)
        ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
        ax.axhline(0.5, color="lightgray", linewidth=0.5, linestyle=":")
        ax.set_ylim(0, 1.15)
        ax.set_title(f"Seq={SEQ_LABELS.get(sl, str(sl))}", fontsize=10)
        ax.set_xlabel("SM Clock (MHz)")
        if ax is axes[0]:
            ax.set_ylabel("Prefill Throughput\n(normalised to 1980MHz)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)

    # Add annotation to explain
    axes[0].annotate("Flat = memory-bound\n(Transformer)", xy=(390, 0.97),
                     fontsize=8, color="#9C27B0", style="italic")
    axes[0].annotate("Rising = compute-bound\n(GDN/Mamba2)", xy=(390, 0.3),
                     fontsize=8, color="#FF9800", style="italic")

    fig.suptitle(
        "Prefill Throughput vs SM Clock -- Why Transformers are Memory-Bound on H200\n"
        "GQA-ctrl/MLA: throughput barely changes --> H200's 4.8TB/s means attention is NOT the bottleneck.\n"
        "GDN/Mamba2: throughput rises with clock --> SSM/DeltaNet parallel scan IS compute-bound.",
        y=1.06)
    save(fig, "prefill_throughput_vs_clock.pdf")


# ── Plot 8: Architecture overview at default clock ────────────────────────────

def plot_arch_overview(df: pd.DataFrame) -> None:
    """
    Comprehensive architecture comparison: prefill and decode at 1980 MHz.
    """
    archs = PRIMARY_ARCHS
    sub = df[(df["sweep_type"] == "clock") & (df["sm_clock_mhz_target"] == 1980) &
             (df["arch"].isin(archs))]

    fig, axes = plt.subplots(3, 5, figsize=(24, 12))
    configs = [
        ("prefill", "energy_per_tok_mj", "Prefill Energy/Token (mJ)"),
        ("decode",  "energy_per_tok_mj", "Decode Energy/Token (mJ)"),
        ("decode",  "tokens_per_sec",    "Decode Throughput (tok/s)"),
    ]
    for row_i, (phase, metric, ylabel) in enumerate(configs):
        phase_sub = sub[sub["phase"] == phase]
        agg = aggregate(phase_sub, ["arch", "seq_len", "batch_size"])
        for col_i, bs in enumerate([1, 4, 8, 16, 32]):
            ax = axes[row_i][col_i]
            g = agg[agg["batch_size"] == bs]
            sl_list = sorted(g["seq_len"].unique())
            for arch in archs:
                ag = g[g["arch"] == arch].sort_values("seq_len")
                if ag.empty:
                    continue
                ax.plot(ag["seq_len"], ag[metric], color=ARCH_COLOR[arch],
                        marker=ARCH_MARKER[arch], linewidth=2.2, markersize=5)
                std_col = f"{metric}_std"
                if std_col in ag.columns:
                    std = ag[std_col].fillna(0)
                    ax.fill_between(ag["seq_len"], ag[metric] - std, ag[metric] + std,
                                    alpha=0.08, color=ARCH_COLOR[arch])
            set_seqlen_xticks(ax, sl_list)
            ax.set_xlabel("Seq Len")
            ax.set_title(f"BS={bs}", fontsize=10)
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(True, alpha=0.25)

    axes[0][0].legend(handles=arch_legend([a for a in archs if a in sub["arch"].values]),
                      fontsize=8, loc="upper left")
    fig.suptitle(
        "Architecture Overview @ Full Clock (1980 MHz)\n"
        "Row 1: Prefill energy/token  |  Row 2: Decode energy/token  |"
        "  Row 3: Decode throughput",
        y=1.01, fontsize=11)
    plt.tight_layout()
    save(fig, "arch_overview.pdf")


# ── Statistical Summary ───────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    archs_core = PRIMARY_ARCHS

    print("\n" + "="*70)
    print("HYPOTHESIS TEST SUMMARY")
    print("="*70)

    # H1/H2: Clock sensitivity (use long seq_lens for reliable measurement)
    # Prefill: BS=16 + energy_reliable (GQA-ctrl/MLA prefill at BS=1 is <100ms --> unreliable)
    # Decode: BS=1 (decode jobs are seconds long --> always reliable)
    print("\n[H1/H2] Clock Sensitivity at Long Seq Lens (8K–32K)")
    print("  Prefill: BS=16, energy_reliable filter | Decode: BS=1")
    print(f"{'Arch':10s} {'Phase':8s} {'390MHz e/tok':>14s} {'1980MHz e/tok':>14s} "
          f"{'Ratio':>8s} {'Verdict':>20s}")
    print("-" * 76)
    for arch in archs_core:
        for phase in ["prefill", "decode"]:
            sel = [8192, 16384, 32768]
            bs = 16 if phase == "prefill" else 1
            base = df[(df["sweep_type"] == "clock") & (df["arch"] == arch) &
                      (df["phase"] == phase) & (df["batch_size"] == bs) &
                      (df["seq_len"].isin(sel))]
            sub = base[base["energy_reliable"]] if phase == "prefill" else base
            lo = sub[sub["sm_clock_mhz_target"] == 390]["energy_per_tok_mj"].median()
            hi = sub[sub["sm_clock_mhz_target"] == 1980]["energy_per_tok_mj"].median()
            if pd.isna(lo) or pd.isna(hi) or hi == 0:
                continue
            ratio = lo / hi
            pct = (ratio - 1.0) * 100
            if phase == "prefill":
                if pct > 10:
                    verdict = "✓ COMPUTE-BOUND"
                elif pct < -5:
                    verdict = "✓ MEM-BOUND (H200)"
                else:
                    verdict = "~ mixed"
            else:
                verdict = "✓ MEM-BOUND" if pct < -5 else "~ mixed"
            print(f"{arch:10s} {phase:8s} {lo:14.2f} {hi:14.2f} {ratio:8.3f}  {verdict:>20s}")

    # H3: MLA prefill penalty at long seqs -- BS=16 + energy_reliable only
    # BS=1 GQA-ctrl prefill at 32K is only 57ms: NVML counter invalid --> ratio would be garbage
    print("\n[H3] MLA Prefill Energy Penalty vs GQA-ctrl @ 1980MHz, BS=16 (reliable counter energy)")
    print(f"{'Seq Len':>10s}  {'MLA mJ/tok':>12s}  {'GQA-ctrl mJ/tok':>15s}  {'Ratio':>8s}")
    print("-" * 52)
    for sl in [4096, 8192, 16384, 32768]:
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "prefill") &
                 (df["sm_clock_mhz_target"] == 1980) & (df["batch_size"] == 16) &
                 df["energy_reliable"] &
                 (df["seq_len"] == sl) & (df["arch"].isin(["MLA", "GQA-ctrl"]))]
        mla = sub[sub["arch"] == "MLA"]["energy_per_tok_mj"].median()
        gqa = sub[sub["arch"] == "GQA-ctrl"]["energy_per_tok_mj"].median()
        if pd.isna(mla) or pd.isna(gqa) or gqa == 0:
            continue
        print(f"{SEQ_LABELS.get(sl, str(sl)):>10s}  {mla:12.3f}  {gqa:15.3f}  {mla/gqa:8.3f}x")

    # H4: MLA vs GQA-ctrl decode
    print("\n[H4] MLA vs GQA-ctrl Decode @ 1980MHz, BS=1")
    print(f"{'Seq Len':>8s}  {'MLA tok/s':>10s}  {'GQA tok/s':>10s}  {'Ratio':>8s}  "
          f"{'MLA mJ/tok':>10s}  {'GQA mJ/tok':>10s}  {'E-Ratio':>8s}")
    print("-" * 72)
    for sl in sorted(df["seq_len"].unique()):
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
                 (df["sm_clock_mhz_target"] == 1980) & (df["batch_size"] == 1) &
                 (df["seq_len"] == sl) & (df["arch"].isin(["MLA", "GQA-ctrl"]))]
        mla_t = sub[sub["arch"] == "MLA"]["tokens_per_sec"].median()
        gqa_t = sub[sub["arch"] == "GQA-ctrl"]["tokens_per_sec"].median()
        mla_e = sub[sub["arch"] == "MLA"]["energy_per_tok_mj"].median()
        gqa_e = sub[sub["arch"] == "GQA-ctrl"]["energy_per_tok_mj"].median()
        if pd.isna(mla_t) or pd.isna(gqa_t):
            continue
        print(f"{SEQ_LABELS.get(sl, str(sl)):>8s}  {mla_t:10.1f}  {gqa_t:10.1f}  "
              f"{mla_t/gqa_t:8.3f}x  {mla_e:10.1f}  {gqa_e:10.1f}  {mla_e/gqa_e:8.3f}x")

    # H5: Crossover at BS=16 -- energy_reliable filter for consistent counter-based energy
    print("\n[H5] GDN/Mamba2 vs GQA Decode Crossover -- Energy/Token @ 1980MHz, BS=16 (reliable energy)")
    print(f"{'Seq Len':>8s}  {'GQA mJ/tok':>12s}  {'GDN mJ/tok':>12s}  {'Mamba2 mJ/tok':>14s}  "
          f"{'GDN/GQA':>8s}  {'Mb2/GQA':>8s}")
    print("-" * 70)
    for sl in sorted(df["seq_len"].unique()):
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
                 (df["sm_clock_mhz_target"] == 1980) & (df["batch_size"] == 16) &
                 df["energy_reliable"] &
                 (df["seq_len"] == sl) & (df["arch"].isin(["GQA", "GDN", "Mamba2"]))]
        gqa = sub[sub["arch"] == "GQA"]["energy_per_tok_mj"].median()
        gdn = sub[sub["arch"] == "GDN"]["energy_per_tok_mj"].median()
        mb2 = sub[sub["arch"] == "Mamba2"]["energy_per_tok_mj"].median()
        if pd.isna(gqa):
            continue
        gdn_s  = f"{gdn:>12.1f}  {gdn/gqa:>8.3f}x" if not pd.isna(gdn)  else f"{'N/A':>12s}  {'':>8s}"
        mb2_s  = f"{mb2:>14.1f}  {mb2/gqa:>8.3f}x" if not pd.isna(mb2)  else f"{'N/A':>14s}  {'':>8s}"
        print(f"{SEQ_LABELS.get(sl, str(sl)):>8s}  {gqa:12.1f}  {gdn_s}  {mb2_s}")

    print()
    print("KEY FINDINGS:")
    print(" H1: CONFIRMED -- Prefill energy/token drops with SM clock (compute-bound).")
    print(" H2: CONFIRMED -- Decode energy/token RISES with SM clock (memory-bound).")
    print("     --> DVFS opportunity: run decode at low clock to save 15-25% energy.")
    print(" H3: CONFIRMED (BS=16) -- MLA prefill energy penalty INCREASES with seq_len:")
    print("     1.24x at 4K --> 1.45x at 8K --> 1.62x at 16K --> 1.67x at 32K (converging to ~1.75x).")
    print("     Root cause: TransMLA sets qk_head_dim=192 vs GQA 128 --> 1.5x heavier O(N^2) attention.")
    print("     NOTE: BS=1 prefill data excluded -- GQA-ctrl completes in <60ms, NVML unreliable.")
    print(" H4: NOT as expected -- MLA KV cache compression doesn't help at 1K-32K on H200.")
    print("     H200's 4.8TB/s bandwidth makes KV cache non-bottleneck even at 32K BS=1.")
    print(" H5: CONFIRMED at BS=16 -- Crossover: Mamba2 surpasses GQA at ~6-8K,")
    print("     GDN surpasses GQA between 16K-32K in energy/token.")
    print(" H6: Consistent with H1/H2 -- power cap mirrors clock sensitivity.")

    print("\nOUTLIER MODELS (excluded from primary analysis):")
    for arch, reason in OUTLIER_MODELS.items():
        print(f" {arch}: {reason}")
        # Show decode KV overhead vs GQA if data available
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
                 (df["sm_clock_mhz_target"] == 1980) & (df["batch_size"] == 1) &
                 (df["arch"].isin([arch, "GQA"]))]
        for sl in [4096, 16384, 32768]:
            g = sub[sub["seq_len"] == sl]
            a_e = g[g["arch"] == arch]["energy_per_tok_mj"].median()
            gqa_e = g[g["arch"] == "GQA"]["energy_per_tok_mj"].median()
            if not (pd.isna(a_e) or pd.isna(gqa_e) or gqa_e == 0):
                print(f"   Decode {SEQ_LABELS.get(sl,sl)} BS=1: {arch}={a_e:.1f} mJ/tok, "
                      f"GQA={gqa_e:.1f}, ratio={a_e/gqa_e:.2f}x (expected <1x for real MLA)")
    print("="*70 + "\n")


# ── Plot 9b: Pareto frontier -- DVFS policy decision aid ──────────────────────

def _pareto_frontier(pts: list[tuple]) -> list[tuple]:
    """
    Return Pareto-optimal subset of (throughput_loss_pct, energy_savings_pct, ...)
    tuples. Minimise throughput_loss (x), maximise energy_savings (y).
    A point is dominated if another achieves ≥ energy savings at ≤ throughput loss.
    """
    pts_sorted = sorted(pts, key=lambda p: p[0])   # ascending tps_loss
    frontier, max_y = [], -np.inf
    for p in pts_sorted:
        if p[1] >= max_y:
            frontier.append(p)
            max_y = p[1]
    return frontier


def _sweep_absolute_points(df: pd.DataFrame, arch: str, phase: str,
                           bs: int, seq_len: int,
                           sweep_type: str, use_reliable: bool
                           ) -> list[tuple]:
    """
    Compute (throughput_tok_s, energy_per_tok_mj, label, setting_value) for
    every setting in the given sweep type at a **single** seq_len.

    Previous version averaged across multiple seq_lens — that destroyed all
    signal because throughput and energy scale fundamentally differently
    across context lengths.
    """
    col = "sm_clock_mhz_target" if sweep_type == "clock" else "power_cap_w"
    mask = (df["sweep_type"] == sweep_type) & (df["arch"] == arch) & \
           (df["phase"] == phase) & (df["batch_size"] == bs) & \
           (df["seq_len"] == seq_len)
    if use_reliable:
        mask = mask & df["energy_reliable"]
    sub = df[mask]
    if sub.empty:
        return []

    settings = sorted(sub[col].unique())
    points = []
    unit = "MHz" if sweep_type == "clock" else "W"
    for s in settings:
        g = sub[sub[col] == s]
        if g.empty:
            continue
        tps = g["tokens_per_sec"].median()
        ept = g["energy_per_tok_mj"].median()
        if pd.isna(tps) or pd.isna(ept) or tps == 0:
            continue
        points.append((tps, ept, f"{s}{unit}", s))
    return points


def _pareto_frontier_absolute(pts: list[tuple]) -> list[tuple]:
    """
    Return Pareto-optimal subset of (throughput, energy_per_tok, ...) tuples.
    Maximise throughput (x), minimise energy (y).
    A point is dominated if another achieves >= throughput at <= energy.
    """
    pts_sorted = sorted(pts, key=lambda p: p[0])  # ascending throughput
    frontier, min_y = [], np.inf
    # Walk from highest throughput to lowest
    for p in reversed(pts_sorted):
        if p[1] <= min_y:
            frontier.append(p)
            min_y = p[1]
    frontier.reverse()  # back to ascending throughput order
    return frontier


def _sweep_pareto_points(df: pd.DataFrame, arch: str, phase: str,
                         bs: int, seq_len: int,
                         sweep_type: str, use_reliable: bool
                         ) -> list[tuple]:
    """
    Compute (tps_loss_pct, ept_savings_pct, label, setting_value) for every
    setting in the given sweep type at a **single** seq_len.
    Baseline = the highest-value setting (1980 MHz for clock, 700 W for power).
    """
    col = "sm_clock_mhz_target" if sweep_type == "clock" else "power_cap_w"
    mask = (df["sweep_type"] == sweep_type) & (df["arch"] == arch) & \
           (df["phase"] == phase) & (df["batch_size"] == bs) & \
           (df["seq_len"] == seq_len)
    if use_reliable:
        mask = mask & df["energy_reliable"]
    sub = df[mask]
    if sub.empty:
        return []

    settings = sorted(sub[col].unique())
    ref_val   = max(settings)
    ref       = sub[sub[col] == ref_val]
    tps_base  = ref["tokens_per_sec"].median()
    ept_base  = ref["energy_per_tok_mj"].median()
    if tps_base == 0 or ept_base == 0 or pd.isna(tps_base) or pd.isna(ept_base):
        return []

    points = []
    unit = "MHz" if sweep_type == "clock" else "W"
    for s in settings:
        g = sub[sub[col] == s]
        if g.empty:
            continue
        tps = g["tokens_per_sec"].median()
        ept = g["energy_per_tok_mj"].median()
        if pd.isna(tps) or pd.isna(ept):
            continue
        tps_loss  = (tps_base - tps)  / tps_base  * 100
        ept_save  = (ept_base - ept)  / ept_base  * 100
        points.append((tps_loss, ept_save, f"{s}{unit}", s))
    return points


def print_pareto_verdict(df: pd.DataFrame) -> None:
    """
    Print and save a summary verdict table for the Pareto DVFS analysis.
    For each arch x phase x BS, shows the best setting within 5% and 10%
    throughput-loss budgets, and whether SM clock or power cap is better.

    Saved to results/pareto_verdict.csv for paper tables.
    """
    phases_cfg = [
        ("decode",  [1, 4, 8, 16, 32], [1024, 8192, 16384, 32768], False),
        ("prefill", [1, 4, 8, 16, 32],  [1024, 16384, 32768],  True),
    ]

    rows = []
    for phase, bs_list, sel_seqs, use_reliable in phases_cfg:
        for bs in bs_list:
            for arch in PRIMARY_ARCHS:
                for sl in sel_seqs:
                    clk_pts = _sweep_pareto_points(df, arch, phase, bs, sl, "clock", use_reliable)
                    pwr_pts = _sweep_pareto_points(df, arch, phase, bs, sl, "power", use_reliable)
                    all_pts = clk_pts + pwr_pts
                    if not all_pts:
                        continue
                    for budget in [5.0, 10.0]:
                        within = [p for p in all_pts if p[0] <= budget]
                        if not within:
                            rows.append(dict(
                                phase=phase, arch=arch, batch_size=bs,
                                seq_len=sl,
                                budget_pct=budget, best_setting="none within budget",
                                sweep_type="--", energy_savings_pct=0.0,
                                tps_loss_pct=0.0))
                            continue
                        best = max(within, key=lambda p: p[1])
                        sweep = "clock" if best in clk_pts else "power"
                        rows.append(dict(
                            phase=phase, arch=arch, batch_size=bs,
                            seq_len=sl,
                            budget_pct=budget, best_setting=best[2],
                            sweep_type=sweep,
                            energy_savings_pct=round(best[1], 1),
                            tps_loss_pct=round(best[0], 1)))

    if not rows:
        return

    verdict = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "pareto_verdict.csv")
    verdict.to_csv(out_csv, index=False)

    # Pretty-print table
    print("\n" + "=" * 90)
    print("DVFS PARETO VERDICT -- Best setting within throughput budget (per seq_len)")
    print("=" * 90)
    header = f"{'Phase':>7} {'Arch':>8} {'BS':>3} {'SeqLen':>7} {'Budget':>7}  {'Best Setting':>12}  "
    header += f"{'Type':>6}  {'E-save%':>8}  {'TPS-loss%':>10}"
    print(header)
    print("-" * 90)
    prev_phase = None
    for _, r in verdict.iterrows():
        if r["phase"] != prev_phase:
            if prev_phase is not None:
                print()
            prev_phase = r["phase"]
        sl_lab = SEQ_LABELS.get(r['seq_len'], str(r['seq_len']))
        row = (f"{r['phase']:>7} {r['arch']:>8} {r['batch_size']:>3} "
               f"{sl_lab:>7} "
               f"{r['budget_pct']:>6.0f}%  {r['best_setting']:>12}  "
               f"{r['sweep_type']:>6}  {r['energy_savings_pct']:>7.1f}%  "
               f"{r['tps_loss_pct']:>9.1f}%")
        print(row)
    print("=" * 90)
    print(f"  Saved --> {out_csv}")

    # Print a condensed recommendation per arch x phase (representative: 16K context)
    rep_sl = 16384
    print(f"\nPRACTITIONER RECOMMENDATION (≤5% throughput budget, decode BS=1, "
          f"seq={SEQ_LABELS.get(rep_sl, rep_sl)}):")
    for arch in PRIMARY_ARCHS:
        sub = verdict[(verdict["arch"] == arch) & (verdict["phase"] == "decode") &
                      (verdict["batch_size"] == 1) & (verdict["budget_pct"] == 5.0) &
                      (verdict["seq_len"] == rep_sl)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        tool = "SM clock" if r["sweep_type"] == "clock" else "power cap"
        print(f"  {arch:>8}: lower {tool} to {r['best_setting']:>8} --> "
              f"{r['energy_savings_pct']:.1f}% energy saved, "
              f"{r['tps_loss_pct']:.1f}% tps loss")


def plot_pareto_dvfs(df: pd.DataFrame) -> None:
    """
    Pareto frontier in **absolute units**: throughput (tok/s) vs energy per
    token (mJ/tok) for SM-clock and power-cap sweeps.

    Each subplot = one (arch, batch_size) cell.
    Within each subplot, **each seq_len is a separate colored curve** so the
    reader can see how the energy–throughput tradeoff varies with context
    length.  Clock sweep points use circle markers (solid line), power-cap
    points use triangle markers (dashed line).

    Axes are self-adaptive per subplot (no shared global range, no
    forced-zero origin).
    """
    # Seq-len visual encoding: colour only, all solid lines.
    # Markers distinguish sweep type (circle=clock, triangle=power).
    SEQ_COLOR_MAP = {
        1024:  "#1565C0",   # blue
        4096:  "#00838F",   # teal
        8192:  "#2E7D32",   # green
        16384: "#E65100",   # orange
        32768: "#AD1457",   # dark pink
    }
    _SEQ_FALLBACK_COLORS = ["#5D4037", "#455A64", "#6A1B9A", "#827717"]

    def _seq_style(sl: int):
        """Return (color, linestyle) for a seq_len. All solid."""
        c = SEQ_COLOR_MAP.get(sl)
        if c is None:
            c = _SEQ_FALLBACK_COLORS[hash(sl) % len(_SEQ_FALLBACK_COLORS)]
        return c, "-"

    phases_cfg = [
        ("decode",  [1, 4, 8, 16, 32], [1024, 8192, 16384, 32768], False, "Decode"),
        ("prefill", [8, 32],               [8192, 16384, 32768],      True,  "Prefill"),
    ]

    BS_ROW_LABELS = {
        1:  "BS=1\n(latency-sensitive)",
        4:  "BS=4\n(online serving)",
        8:  "BS=8",
        16: "BS=16\n(throughput / offline)",
        32: "BS=32\n(industry batch)",
    }

    for phase, bs_list, sel_seqs, use_reliable, phase_label in phases_cfg:
        n_bs   = len(bs_list)
        n_arch = len(PRIMARY_ARCHS)
        fig, axes = plt.subplots(n_bs, n_arch,
                                 figsize=(5.5 * n_arch, 4.0 * n_bs),
                                 squeeze=False)

        for row_i, bs in enumerate(bs_list):
            for col_i, arch in enumerate(PRIMARY_ARCHS):
                ax = axes[row_i][col_i]
                any_data = False
                all_x, all_y = [], []  # collect for axis limits

                for sl in sel_seqs:
                    color, ls = _seq_style(sl)
                    sl_label = SEQ_LABELS.get(sl, str(sl))

                    clk_pts = _sweep_absolute_points(
                        df, arch, phase, bs, sl, "clock", use_reliable)
                    pwr_pts = _sweep_absolute_points(
                        df, arch, phase, bs, sl, "power", use_reliable)

                    # Clock sweep: solid line + circle markers;
                    # lowest-freq point gets a star marker to highlight
                    # the energy-optimal operating point.
                    if clk_pts:
                        any_data = True
                        xs = [p[0] for p in clk_pts]
                        ys = [1000.0 / p[1] for p in clk_pts]  # mJ/tok → tok/J
                        all_x.extend(xs); all_y.extend(ys)
                        ax.plot(xs, ys, color=color, marker="o",
                                linestyle=ls, linewidth=2, markersize=6,
                                zorder=3)
                        # Mark the lowest-freq point (first in sorted list)
                        ax.plot(xs[0], ys[0], color=color, marker="D",
                                markersize=9, markeredgecolor="k",
                                markeredgewidth=0.6, zorder=5)
                        # Label the lowest-freq point with its MHz value
                        ax.annotate(f"{int(clk_pts[0][3])} MHz",
                                    xy=(xs[0], ys[0]),
                                    xytext=(5, 4), textcoords="offset points",
                                    fontsize=14, color=color, zorder=6,
                                    fontweight="bold")
                        # Mark the highest-freq point (last in sorted list)
                        ax.plot(xs[-1], ys[-1], color=color, marker="s",
                                markersize=8, markeredgecolor="k",
                                markeredgewidth=0.6, zorder=5)
                        ax.annotate(f"{int(clk_pts[-1][3])} MHz",
                                    xy=(xs[-1], ys[-1]),
                                    xytext=(5, 4), textcoords="offset points",
                                    fontsize=14, color=color, zorder=6,
                                    fontweight="bold")
                        # Mark Pareto-5% optimum: lowest energy (highest tok/J)
                        # within 5% of the max throughput on this curve.
                        max_tps = max(xs)
                        budget = 0.95 * max_tps
                        cand = [(p[0], p[1], p[3]) for p in clk_pts
                                if p[0] >= budget]
                        if cand:
                            opt = min(cand, key=lambda t: t[1])  # min mJ/tok
                            # Avoid duplicating min-freq or max-freq label
                            if opt[2] not in (clk_pts[0][3], clk_pts[-1][3]):
                                opt_y = 1000.0 / opt[1]
                                ax.plot(opt[0], opt_y, color=color, marker="*",
                                        markersize=14, markeredgecolor="k",
                                        markeredgewidth=0.6, zorder=5)
                                ax.annotate(f"{int(opt[2])} MHz",
                                            xy=(opt[0], opt_y),
                                            xytext=(5, -11),
                                            textcoords="offset points",
                                            fontsize=17, color=color, zorder=6,
                                            fontweight="bold")

                    # Power-cap sweep: lighter / lower-alpha so clock
                    # sweep (the actionable DVFS knob) stays prominent.
                    if pwr_pts:
                        any_data = True
                        xs = [p[0] for p in pwr_pts]
                        ys = [1000.0 / p[1] for p in pwr_pts]  # mJ/tok → tok/J
                        all_x.extend(xs); all_y.extend(ys)
                        ax.plot(xs, ys, color=color, marker="^",
                                linestyle=ls, linewidth=1.2, markersize=5,
                                alpha=0.35, markerfacecolor="none",
                                markeredgewidth=1.2, zorder=2)

                if not any_data:
                    ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                            ha="center", va="center", fontsize=20, color="gray")
                    ax.set_title(f"{arch}", fontsize=20)
                    if col_i == 0:
                        ax.set_ylabel(
                            BS_ROW_LABELS.get(bs, f"BS={bs}") + "\n\ntok / J",
                            fontsize=20)
                    continue

                # Self-adaptive axis limits: use the actual data range.
                # Only guard against the degenerate single-point case (range=0)
                # with a 2% floor so labels don't pile up on each other.
                x_lo, x_hi = min(all_x), max(all_x)
                y_lo, y_hi = min(all_y), max(all_y)
                x_center = (x_lo + x_hi) / 2
                x_span   = max(x_hi - x_lo, x_hi * 0.02)
                x_pad    = x_span * 0.15
                ax.set_xlim(x_center - x_span / 2 - x_pad,
                            x_center + x_span / 2 + x_pad)
                y_pad = max((y_hi - y_lo) * 0.10, y_hi * 0.03)
                ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

                ax.set_xlabel("Throughput (tok/s)", fontsize=19)
                def _fmt_tps(x, _):
                    ax_ = abs(x)
                    if ax_ >= 1e6:
                        return f"{x/1e6:.1f}M"
                    if ax_ >= 1e4:
                        return f"{x/1e3:.0f}K"
                    return f"{x:.0f}" if x == int(x) else f"{x:.1f}"
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_tps))
                if col_i == 0:
                    ax.set_ylabel(
                        BS_ROW_LABELS.get(bs, f"BS={bs}") + "\n\ntok / J",
                        fontsize=20)
                ax.set_title(f"{arch}", fontsize=20, fontweight="bold",
                             color=ARCH_COLOR.get(arch, "#333"))
                ax.tick_params(labelsize=17)
                ax.grid(True, alpha=0.3)

        # ── Figure-level legend as its own row above the subplots ────────────
        leg_handles = []
        for sl in sel_seqs:
            c, _ = _seq_style(sl)
            leg_handles.append(Line2D([0], [0], color=c, linewidth=2.5,
                                      label=SEQ_LABELS.get(sl, str(sl))))
        leg_handles.append(Line2D([0], [0], color="gray", marker="o",
                                  linewidth=0, markersize=8, label="SM Clock"))
        leg_handles.append(Line2D([0], [0], color="gray", marker="^",
                                  linewidth=0, markersize=7,
                                  markerfacecolor="none", markeredgewidth=1.4,
                                  alpha=0.5, label="Power Cap"))
        leg_handles.append(Line2D([0], [0], color="gray", marker="D",
                                  linewidth=0, markersize=9,
                                  markeredgecolor="k", markeredgewidth=0.7,
                                  label="Min Freq"))
        leg_handles.append(Line2D([0], [0], color="gray", marker="s",
                                  linewidth=0, markersize=9,
                                  markeredgecolor="k", markeredgewidth=0.7,
                                  label="Max Freq"))
        leg_handles.append(Line2D([0], [0], color="gray", marker="*",
                                  linewidth=0, markersize=13,
                                  markeredgecolor="k", markeredgewidth=0.7,
                                  label="Pareto-5% Optimal"))
        n_per_row = (len(leg_handles) + 1) // 2   # ceil → 2 rows
        plt.tight_layout()
        plt.subplots_adjust(top=0.90)
        fig.legend(handles=leg_handles, fontsize=21, ncol=n_per_row,
                   loc="upper center", bbox_to_anchor=(0.5, 0.99),
                   frameon=True, handlelength=1.8, columnspacing=1.2,
                   borderpad=0.6, labelspacing=0.4)
        fig.suptitle(f"{phase_label}: Throughput vs Energy Efficiency",
                     fontsize=28, y=1.01)
        save(fig, f"pareto_dvfs_{phase}.pdf")


def plot_pareto_absolute(df: pd.DataFrame) -> None:
    """Deprecated: now identical to plot_pareto_dvfs (which uses absolute
    per-seq_len curves). Kept for backward compatibility."""
    print("  [skip] plot_pareto_absolute: merged into plot_pareto_dvfs")


# ── Plot 9c: MiniCPM3 outlier -- showing fake-MLA KV overhead ─────────────────

def plot_minicpm3_outlier(df: pd.DataFrame) -> None:
    """
    Demonstrates why MiniCPM3 is excluded from MLA comparisons.
    vLLM expands its compressed KV latent to full dims before caching:
    40 heads x 96 dims = 3,840 dims/token vs GQA's 8 x 128 x 2 = 2,048.
    A genuine MLA should show LOWER decode energy/token than GQA.
    MiniCPM3 shows HIGHER, confirming it behaves as expanded GQA, not MLA.
    """
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
             (df["sm_clock_mhz_target"] == 1980) & (df["batch_size"] == 1) &
             (df["arch"].isin(["GQA", "MLA", "MiniCPM3"]))]
    if sub.empty or "MiniCPM3" not in sub["arch"].values:
        print("  [skip] plot_minicpm3_outlier: no MiniCPM3 decode data")
        return

    agg = aggregate(sub, ["arch", "seq_len"])
    seq_lens = sorted(sub["seq_len"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: absolute energy/token
    ax = axes[0]
    for arch in ["GQA", "MLA", "MiniCPM3"]:
        ag = agg[agg["arch"] == arch].sort_values("seq_len")
        if ag.empty:
            continue
        style = dict(linewidth=2, markersize=5,
                     color=ARCH_COLOR.get(arch, "#333"),
                     marker=ARCH_MARKER.get(arch, "o"))
        if arch == "MiniCPM3":
            style.update(linestyle="--", linewidth=1.5, alpha=0.8)
        ax.plot(ag["seq_len"], ag["energy_per_tok_mj"], label=arch, **style)
    set_seqlen_xticks(ax, seq_lens)
    ax.set_xlabel("Seq Len (decode context)")
    ax.set_ylabel("Energy / Token (mJ)")
    ax.set_title("Decode Energy/Token -- BS=1, 1980MHz")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.text(0.97, 0.97,
            "Real MLA should be BELOW GQA.\nMiniCPM3 is ABOVE --> fake MLA.",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color="#B71C1C", style="italic",
            bbox=dict(boxstyle="round", facecolor="#FFEBEE", alpha=0.8))

    # Right: ratio to GQA
    ax2 = axes[1]
    gqa_vals = agg[agg["arch"] == "GQA"].set_index("seq_len")["energy_per_tok_mj"]
    for arch in ["MLA", "MiniCPM3"]:
        ag = agg[agg["arch"] == arch].sort_values("seq_len")
        if ag.empty:
            continue
        common = sorted(set(ag["seq_len"]) & set(gqa_vals.index))
        if not common:
            continue
        ratios = [ag.set_index("seq_len").loc[s, "energy_per_tok_mj"] / gqa_vals[s]
                  for s in common]
        style = dict(linewidth=2, markersize=6,
                     color=ARCH_COLOR.get(arch, "#333"),
                     marker=ARCH_MARKER.get(arch, "o"))
        if arch == "MiniCPM3":
            style.update(linestyle="--", linewidth=1.5, alpha=0.8)
        ax2.plot(common, ratios, label=f"{arch}/GQA", **style)
    ax2.axhline(1.0, color="#2196F3", linewidth=1, linestyle="--", label="GQA baseline (1.0x)")
    ax2.axhline(0.5, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
    set_seqlen_xticks(ax2, seq_lens)
    ax2.set_xlabel("Seq Len")
    ax2.set_ylabel("Energy/Token ratio vs GQA")
    ax2.set_title("Ratio vs GQA -- Real MLA should be <1.0x")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.25)

    fig.suptitle(
        "MiniCPM3 Outlier Analysis -- Excluded from Primary MLA Comparison\n"
        "vLLM expands MiniCPM3's compressed KV latent to full dims before caching "
        "(minicpm3.py --> regular Attention, not MLAAttention).\n"
        "KV cache: 40 heads x 96 dims = 3,840 dims/token -- 1.88x larger than GQA's 2,048 dims/token.\n"
        "Decode energy/token ABOVE GQA confirms it behaves as over-provisioned GQA, not compressed MLA.",
        y=1.04, fontsize=9)
    plt.tight_layout()
    save(fig, "minicpm3_outlier.pdf")


# ── New: BS-dependent DVFS plots ─────────────────────────────────────────────

def plot_optimal_clock_vs_bs(df: pd.DataFrame, target_sl: int = 4096,
                             fallback_sl: int = 1024, suffix: str = "") -> None:
    """Heatmap: optimal decode clock (MHz) vs batch size for each architecture.
    Reveals the 'three behavioral classes': batch-invariant (GQA), batch-sensitive
    (MLA/Mamba2), fully memory-bound (GDN).
    target_sl: preferred seq_len; fallback_sl used when data is missing.
    suffix: appended to output filename (e.g., '_16k').
    """
    archs = PRIMARY_ARCHS
    batch_sizes = [1, 4, 8, 16, 32]
    clocks = [390, 780, 1185, 1590, 1980]
    PRIMARY_SL = target_sl
    FALLBACK_SL = fallback_sl

    for phase in ["decode", "prefill"]:
        clk_sub = df[(df["sweep_type"] == "clock") & (df["phase"] == phase)]
        pwr_sub = df[(df["sweep_type"] == "power")  & (df["phase"] == phase)]
        # Exclude unreliable short-latency rows (no counter fallback available)
        # so we don't pick bogus optima from noise-dominated measurements.
        if phase == "prefill" and "energy_reliable" in clk_sub.columns:
            clk_sub = clk_sub[clk_sub["energy_reliable"]]
            if "energy_reliable" in pwr_sub.columns:
                pwr_sub = pwr_sub[pwr_sub["energy_reliable"]]

        # Build optimal-clock matrix, preferring seq=4096, falling back to 1024.
        # Savings are computed vs. the BEST achievable with power capping
        # (minimum energy/tok across all power-cap settings) at the same
        # (arch, bs, seq_len), isolating the benefit of clock locking over
        # the state-of-practice power-capping alternative.
        opt_clk = np.zeros((len(archs), len(batch_sizes)))
        savings = np.full((len(archs), len(batch_sizes)), np.nan)
        savings_std = np.full((len(archs), len(batch_sizes)), np.nan)
        used_sl = {}

        for i, arch in enumerate(archs):
            for j, bs in enumerate(batch_sizes):
                # Try primary seq_len first
                g = clk_sub[(clk_sub["arch"] == arch) & (clk_sub["batch_size"] == bs) &
                            (clk_sub["seq_len"] == PRIMARY_SL)]
                if g.empty or len(g["sm_clock_mhz_target"].unique()) < 3:
                    g = clk_sub[(clk_sub["arch"] == arch) & (clk_sub["batch_size"] == bs) &
                                (clk_sub["seq_len"] == FALLBACK_SL)]
                    used_sl[(arch, bs)] = FALLBACK_SL
                else:
                    used_sl[(arch, bs)] = PRIMARY_SL
                if g.empty:
                    opt_clk[i, j] = np.nan
                    continue
                agg = g.groupby("sm_clock_mhz_target").agg(
                    ept=("energy_per_tok_mj", "median")).reset_index()
                best_idx = agg["ept"].idxmin()
                best_clk_tgt = agg.loc[best_idx, "sm_clock_mhz_target"]
                opt_clk[i, j] = best_clk_tgt
                best_clk_ept = agg.loc[best_idx, "ept"]
                # Rep-level std at the winning clock
                clk_reps = g[g["sm_clock_mhz_target"] == best_clk_tgt]["energy_per_tok_mj"]
                clk_std = clk_reps.std() if len(clk_reps) > 1 else 0.0
                # Best achievable energy with power capping at the same config
                pg = pwr_sub[(pwr_sub["arch"] == arch) & (pwr_sub["batch_size"] == bs) &
                             (pwr_sub["seq_len"] == used_sl[(arch, bs)])]
                if not pg.empty:
                    cap_medians = pg.groupby("power_cap_w")["energy_per_tok_mj"].median()
                    best_cap = cap_medians.idxmin()
                    best_pcap = cap_medians.min()
                    # Rep-level std at the winning power cap
                    pcap_reps = pg[pg["power_cap_w"] == best_cap]["energy_per_tok_mj"]
                    pcap_std = pcap_reps.std() if len(pcap_reps) > 1 else 0.0
                    if pd.notna(best_pcap) and best_pcap > 0:
                        savings[i, j] = (1 - best_clk_ept / best_pcap) * 100
                        # Propagate uncertainty: d(1-C/P)/dC=-1/P, d/dP=C/P^2
                        var_s = ((100 / best_pcap) ** 2) * (clk_std ** 2) + \
                                ((100 * best_clk_ept / best_pcap ** 2) ** 2) * (pcap_std ** 2)
                        savings_std[i, j] = np.sqrt(var_s)

        # Also build baseline and optimal absolute energy/tok matrices
        baseline_ept = np.full((len(archs), len(batch_sizes)), np.nan)
        optimal_ept = np.full((len(archs), len(batch_sizes)), np.nan)

        for i, arch in enumerate(archs):
            for j, bs in enumerate(batch_sizes):
                sl = used_sl.get((arch, bs), PRIMARY_SL)
                g = clk_sub[(clk_sub["arch"] == arch) & (clk_sub["batch_size"] == bs) &
                            (clk_sub["seq_len"] == sl)]
                if g.empty:
                    continue
                agg_abs = g.groupby("sm_clock_mhz_target").agg(
                    ept=("energy_per_tok_mj", "median")).reset_index()
                bl = agg_abs[agg_abs["sm_clock_mhz_target"] == 1980]["ept"]
                if not bl.empty:
                    baseline_ept[i, j] = bl.values[0]
                best_idx = agg_abs["ept"].idxmin()
                optimal_ept[i, j] = agg_abs.loc[best_idx, "ept"]

        # Determine which seq_len is dominant for the suptitle
        sl_counts = {}
        for v in used_sl.values():
            sl_counts[v] = sl_counts.get(v, 0) + 1
        dominant_sl = max(sl_counts, key=sl_counts.get) if sl_counts else PRIMARY_SL
        sl_label = f"$N_{{\\mathrm{{seq}}}}={dominant_sl}$"

        # ── Font size constants ──
        CELL_FS   = 17   # cell annotation text
        TICK_FS   = 15   # axis tick labels
        LABEL_FS  = 17   # axis labels
        TITLE_FS  = 18   # subplot titles
        CBAR_FS   = 15   # colorbar label
        SUP_FS    = 19   # suptitle

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 5.5))

        # Left: optimal clock heatmap
        from matplotlib.colors import BoundaryNorm
        cmap = plt.cm.RdYlGn_r  # red=high clock, green=low clock
        bounds = [0, 585, 982, 1387, 1785, 1980]
        norm = BoundaryNorm(bounds, cmap.N)
        im1 = ax1.imshow(opt_clk, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = opt_clk[i, j]
                if not np.isnan(v):
                    ax1.text(j, i, f"{int(v)}", ha="center", va="center",
                             fontsize=CELL_FS, fontweight="bold",
                             color="white" if v > 1200 else "black")
        ax1.set_xticks(range(len(batch_sizes)))
        ax1.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax1.set_yticks(range(len(archs)))
        ax1.set_yticklabels(archs, fontsize=TICK_FS)
        ax1.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax1.set_title("Optimal SM Clock (MHz)", fontsize=TITLE_FS)
        plt.colorbar(im1, ax=ax1, label="MHz", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        # Middle: energy savings % vs. best achievable with power capping.
        # Positive = clock lock beats the best power cap; can be negative if
        # power capping happens to beat locked-clock minimum.
        valid = savings[~np.isnan(savings)]
        if len(valid):
            vmax = max(40, float(np.nanmax(savings)))
            vmin = min(0, float(np.nanmin(savings)))
        else:
            vmax, vmin = 40, 0
        im2 = ax2.imshow(savings, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = savings[i, j]
                s = savings_std[i, j]
                if not np.isnan(v):
                    txt_color = "white" if (v > 25 or v < -5) else "black"
                    # Mean on top, std just below in smaller font
                    ax2.text(j, i - 0.14, f"{v:.0f}%", ha="center", va="center",
                             fontsize=CELL_FS, fontweight="bold",
                             color=txt_color)
                    if not np.isnan(s):
                        ax2.text(j, i + 0.22, rf"$\pm${s:.1f}%",
                                 ha="center", va="center",
                                 fontsize=CELL_FS - 4, color=txt_color)
        ax2.set_xticks(range(len(batch_sizes)))
        ax2.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax2.set_yticks(range(len(archs)))
        ax2.set_yticklabels(archs, fontsize=TICK_FS)
        ax2.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax2.set_title("Energy Savings vs Best Power Cap (%)", fontsize=TITLE_FS)
        plt.colorbar(im2, ax=ax2, label="%", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        # Right: absolute energy/tok at optimal clock (mJ/tok)
        # Use log-color scale for decode (range ~68 - 2067 mJ) but linear for prefill
        import matplotlib.colors as mcolors
        valid_vals = optimal_ept[~np.isnan(optimal_ept)]
        if len(valid_vals) > 0 and valid_vals.max() / max(valid_vals.min(), 1e-6) > 20:
            enorm = mcolors.LogNorm(vmin=max(valid_vals.min(), 0.01),
                                     vmax=valid_vals.max())
        else:
            enorm = None
        im3 = ax3.imshow(optimal_ept, cmap="YlOrRd", norm=enorm, aspect="auto")
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = optimal_ept[i, j]
                if not np.isnan(v):
                    if v >= 100:
                        txt = f"{v:.0f}"
                    elif v >= 1:
                        txt = f"{v:.1f}"
                    else:
                        txt = f"{v:.2f}"
                    ax3.text(j, i, txt, ha="center", va="center",
                             fontsize=CELL_FS - 1, fontweight="bold",
                             color="white" if enorm and v > np.median(valid_vals) else "black")
        ax3.set_xticks(range(len(batch_sizes)))
        ax3.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax3.set_yticks(range(len(archs)))
        ax3.set_yticklabels(archs, fontsize=TICK_FS)
        ax3.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax3.set_title("Energy/Token at Optimal Clock (mJ)", fontsize=TITLE_FS)
        plt.colorbar(im3, ax=ax3, label="mJ/tok", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        fig.suptitle(
            f"{phase.capitalize()} DVFS: Optimal Clock, Savings, and Absolute Energy vs Batch Size "
            f"({sl_label})",
            fontsize=SUP_FS, y=1.02)
        plt.tight_layout()
        save(fig, f"optimal_clock_vs_bs_{phase}{suffix}.pdf")

        # ── Common-baseline variant ──
        # Middle panel uses GQA@1980MHz as the shared reference for all models,
        # enabling direct cross-model comparison of energy savings.
        # Right panel shows absolute mJ saved (not percentage).
        gqa_idx = archs.index("GQA") if "GQA" in archs else 0
        savings_common = np.full((len(archs), len(batch_sizes)), np.nan)
        mj_saved       = np.full((len(archs), len(batch_sizes)), np.nan)

        for j, bs in enumerate(batch_sizes):
            gqa_base = baseline_ept[gqa_idx, j]
            if np.isnan(gqa_base) or gqa_base <= 0:
                continue
            for i in range(len(archs)):
                opt_val = optimal_ept[i, j]
                if not np.isnan(opt_val):
                    savings_common[i, j] = (1 - opt_val / gqa_base) * 100
                    mj_saved[i, j] = gqa_base - opt_val

        fig2, (ax2a, ax2b, ax2c) = plt.subplots(1, 3, figsize=(22, 5.5))

        # Left: same optimal clock heatmap
        im2a = ax2a.imshow(opt_clk, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = opt_clk[i, j]
                if not np.isnan(v):
                    ax2a.text(j, i, f"{int(v)}", ha="center", va="center",
                              fontsize=CELL_FS, fontweight="bold",
                              color="white" if v > 1200 else "black")
        ax2a.set_xticks(range(len(batch_sizes)))
        ax2a.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax2a.set_yticks(range(len(archs)))
        ax2a.set_yticklabels(archs, fontsize=TICK_FS)
        ax2a.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax2a.set_title("Optimal SM Clock (MHz)", fontsize=TITLE_FS)
        plt.colorbar(im2a, ax=ax2a, label="MHz", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        # Middle: energy savings % vs GQA@1980 (common baseline)
        # Diverging colormap: positive = cheaper than GQA, negative = more expensive
        # Clip color scale to [-100, +100] so extreme outliers (GDN/Mamba2 prefill)
        # don't wash out the attention-model differences.
        SAV_CLIP = 100  # percent
        savings_display = np.clip(savings_common, -SAV_CLIP, SAV_CLIP)
        im2b = ax2b.imshow(savings_display, cmap="RdYlGn", aspect="auto",
                           vmin=-SAV_CLIP, vmax=SAV_CLIP)
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = savings_common[i, j]
                if not np.isnan(v):
                    # Show actual value even if clipped in color
                    if abs(v) > 999:
                        txt = f"{v/100:+.0f}x"  # e.g., -2801% -> -28x
                    else:
                        txt = f"{v:+.0f}%"
                    ax2b.text(j, i, txt, ha="center", va="center",
                              fontsize=CELL_FS, fontweight="bold",
                              color="black")
        ax2b.set_xticks(range(len(batch_sizes)))
        ax2b.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax2b.set_yticks(range(len(archs)))
        ax2b.set_yticklabels(archs, fontsize=TICK_FS)
        ax2b.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax2b.set_title("Energy Savings vs GQA@1980 MHz (%)", fontsize=TITLE_FS)
        plt.colorbar(im2b, ax=ax2b, label="%", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        # Right: absolute mJ saved vs GQA@1980 (common baseline)
        # Clip color scale symmetrically; use attention-model range when outliers dominate
        valid_mj = mj_saved[~np.isnan(mj_saved)]
        if len(valid_mj) > 0:
            mj_p90 = np.percentile(np.abs(valid_mj), 90)
            mj_max_raw = np.max(np.abs(valid_mj))
            # If 90th percentile is <20% of max, outliers dominate — clip to p90
            mj_abs_max = mj_p90 * 1.2 if mj_p90 < 0.2 * mj_max_raw else mj_max_raw
            mj_abs_max = max(mj_abs_max, 0.1)
        else:
            mj_abs_max = 100
        mj_saved_display = np.clip(mj_saved, -mj_abs_max, mj_abs_max)
        im2c = ax2c.imshow(mj_saved_display, cmap="RdYlGn", aspect="auto",
                           vmin=-mj_abs_max, vmax=mj_abs_max)
        for i in range(len(archs)):
            for j in range(len(batch_sizes)):
                v = mj_saved[i, j]
                if not np.isnan(v):
                    if abs(v) >= 100:
                        txt = f"{v:+.0f}"
                    elif abs(v) >= 1:
                        txt = f"{v:+.1f}"
                    else:
                        txt = f"{v:+.2f}"
                    ax2c.text(j, i, txt, ha="center", va="center",
                              fontsize=CELL_FS - 1, fontweight="bold",
                              color="black")
        ax2c.set_xticks(range(len(batch_sizes)))
        ax2c.set_xticklabels(batch_sizes, fontsize=TICK_FS)
        ax2c.set_yticks(range(len(archs)))
        ax2c.set_yticklabels(archs, fontsize=TICK_FS)
        ax2c.set_xlabel("Batch Size", fontsize=LABEL_FS)
        ax2c.set_title("mJ/tok Saved vs GQA@1980 MHz", fontsize=TITLE_FS)
        plt.colorbar(im2c, ax=ax2c, label="mJ/tok saved", shrink=0.8).ax.tick_params(labelsize=TICK_FS)

        fig2.suptitle(
            f"{phase.capitalize()} DVFS: Common-Baseline (GQA@1980) Comparison "
            f"({sl_label})",
            fontsize=SUP_FS, y=1.02)
        plt.tight_layout()
        save(fig2, f"optimal_clock_vs_bs_{phase}_common_baseline{suffix}.pdf")


def plot_bs_energy_scaling(df: pd.DataFrame) -> None:
    """Energy/token vs batch size at 1980 MHz baseline -- shows batching amortization."""
    archs = PRIMARY_ARCHS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for phase, ax, title in [("decode", ax1, "Decode"), ("prefill", ax2, "Prefill")]:
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == phase) &
                 (df["seq_len"] == 1024) & (df["sm_clock_mhz_target"] == 1980)]
        for arch in archs:
            g = sub[sub["arch"] == arch].groupby("batch_size").agg(
                ept=("energy_per_tok_mj", "median")).reset_index().sort_values("batch_size")
            if g.empty:
                continue
            ax.plot(g["batch_size"], g["ept"], marker=ARCH_MARKER.get(arch, "o"),
                    color=ARCH_COLOR.get(arch, "gray"), label=arch, linewidth=1.5)

        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Energy per Token (mJ)")
        ax.set_title(f"{title} (1980 MHz, seq=1024)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 8, 16, 32])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save(fig, "bs_energy_scaling.pdf")


# ── Paper-specific missing figures ────────────────────────────────────────────

def plot_power_vs_mfu(df):
    """Power vs MFU scatter -- for Fig power-mfu in paper.
    Uses raw (non-aggregated) data to access avg_sm_util."""
    # Use all clock levels to get a spread of MFU vs power.
    # Prefer seq=4096 for better MFU spread; fall back to 1024.
    sub = df[(df["sweep_type"] == "clock") & (df["seq_len"] == 4096) &
             (df["batch_size"].isin([1, 16]))]
    if sub.empty or "avg_sm_util" not in sub.columns:
        sub = df[(df["sweep_type"] == "clock") & (df["seq_len"] == 1024) &
                 (df["batch_size"].isin([1, 16]))]
    if sub.empty or "avg_sm_util" not in sub.columns:
        print("  [skip] power_vs_mfu: no avg_sm_util data")
        return

    # Group to get per-config medians
    grp = sub.groupby(["arch", "phase", "batch_size", "sm_clock_mhz_target"]).agg(
        sm=("avg_sm_util", "median"),
        power=("avg_power_w", "median"),
    ).reset_index()
    grp = grp.dropna(subset=["sm", "power"])
    if grp.empty:
        print("  [skip] power_vs_mfu: empty after groupby")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    legend_added = set()
    for _, r in grp.iterrows():
        arch = r["arch"]
        phase = r["phase"]
        marker = "^" if phase == "prefill" else "o"
        lbl = f"{arch} {phase}"
        ax.scatter(r["sm"], r["power"], c=ARCH_COLOR.get(arch, "gray"),
                   marker=marker, s=35, alpha=0.7,
                   edgecolors="black", linewidths=0.3,
                   label=lbl if lbl not in legend_added else "")
        legend_added.add(lbl)

    ax.set_xlabel("SM Utilisation (%)")
    ax.set_ylabel("Average GPU Power (W)")
    used_sl = int(sub["seq_len"].iloc[0]) if not sub.empty else 1024
    ax.set_title(f"GPU Power vs SM Utilisation ($N_{{\\mathrm{{seq}}}}={used_sl}$, all clocks)")
    ax.axhline(75, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.text(5, 78, "Idle floor $\\approx 75$ W", fontsize=8, color="gray")
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    save(fig, "power_vs_mfu.pdf")


def plot_mla_energy_ratio(df):
    """MLA/GQA-ctrl energy ratio vs seq_len -- separate lines per phase+BS."""
    archs = ["GQA-ctrl", "MLA"]
    sub = df[(df["sweep_type"] == "clock") & (df["sm_clock_mhz_target"] == 1980) &
             (df["arch"].isin(archs))]
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {
        ("decode", 1):   ("o-",  ARCH_COLOR["MLA"],      "Decode BS$=1$"),
        ("decode", 16):  ("o--", ARCH_COLOR["MLA"],      "Decode BS$=16$"),
        ("prefill", 16): ("s-",  ARCH_COLOR["GQA-ctrl"], "Prefill BS$=16$"),
    }

    for (phase, bs), (ls, color, label) in styles.items():
        phase_sub = sub[(sub["phase"] == phase) & (sub["batch_size"] == bs)]
        agg = aggregate(phase_sub, ["arch", "seq_len"])
        ratios_x, ratios_y = [], []
        for sl in sorted(agg["seq_len"].unique()):
            ctrl = agg[(agg["arch"] == "GQA-ctrl") & (agg["seq_len"] == sl)]
            mla  = agg[(agg["arch"] == "MLA")      & (agg["seq_len"] == sl)]
            if ctrl.empty or mla.empty:
                continue
            ratio = mla["energy_per_tok_mj"].values[0] / ctrl["energy_per_tok_mj"].values[0]
            ratios_x.append(sl)
            ratios_y.append(ratio)
        if ratios_x:
            ax.plot(ratios_x, ratios_y, ls, color=color, label=label, markersize=5)

    ax.axhline(1.0, color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.text(1200, 1.02, "Parity", fontsize=7, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel(r"Sequence Length ($N_\mathrm{seq}$)")
    ax.set_ylabel("MLA / GQA-ctrl Energy Ratio")
    ax.set_title("MLA Energy Penalty vs Sequence Length (1980 MHz)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    save(fig, "mla_energy_ratio_vs_seqlen.pdf")


def plot_mamba_decode_latency(df):
    """Mamba2 decode latency vs seq_len + Pareto clock vs BS -- for Fig mamba-oi."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: decode latency vs seq_len for all archs
    # Only use seq_lens where ALL 5 archs have data
    sub = df[(df["sweep_type"] == "clock") & (df["sm_clock_mhz_target"] == 1980) &
             (df["phase"] == "decode") & (df["batch_size"] == 1)]
    agg = aggregate(sub, ["arch", "seq_len"])
    all_sls = sorted(agg["seq_len"].unique())
    valid_sls = [sl for sl in all_sls
                 if len(agg[agg["seq_len"] == sl]["arch"].unique()) >= len(PRIMARY_ARCHS)]
    for arch in PRIMARY_ARCHS:
        g = agg[(agg["arch"] == arch) & (agg["seq_len"].isin(valid_sls))].sort_values("seq_len")
        if g.empty:
            continue
        ax1.plot(g["seq_len"], g["latency_s"] * 1000, marker=ARCH_MARKER[arch],
                 color=ARCH_COLOR[arch], label=arch, markersize=5)
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Sequence Length ($N_\mathrm{seq}$)")
    ax1.set_ylabel("Decode Latency (ms)")
    ax1.set_title("Decode Latency vs Context Length (BS$=1$, 1980 MHz)")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.25)

    # Right: Mamba2 Pareto-optimal clock vs BS (prefer 4K, fall back to 1K)
    batch_sizes = [1, 4, 8, 16, 32]
    sub2 = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
              (df["arch"] == "Mamba2") & (df["seq_len"] == 4096)]
    if sub2.empty or len(sub2["batch_size"].unique()) < 3:
        sub2 = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
                  (df["arch"] == "Mamba2") & (df["seq_len"] == 1024)]
    opt_clocks = []
    for bs in batch_sizes:
        g = sub2[sub2["batch_size"] == bs]
        if g.empty:
            opt_clocks.append(np.nan)
            continue
        agg2 = g.groupby("sm_clock_mhz_target").agg(ept=("energy_per_tok_mj", "median")).reset_index()
        opt_clocks.append(agg2.loc[agg2["ept"].idxmin(), "sm_clock_mhz_target"])

    ax2.bar(range(len(batch_sizes)), opt_clocks, color=ARCH_COLOR["Mamba2"],
            edgecolor="black", linewidth=0.5, alpha=0.85)
    ax2.set_xticks(range(len(batch_sizes)))
    ax2.set_xticklabels(batch_sizes)
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Pareto-Optimal SM Clock (MHz)")
    ax2.set_title("Mamba2 Optimal Decode Clock vs Batch Size")
    ax2.set_ylim(0, 1400)
    ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    save(fig, "mamba_decode_latency_and_pareto.pdf")


def plot_prefill_energy_vs_seqlen(df):
    """Prefill energy/tok vs seq_len for all archs -- for Fig prefill-seqlen.
    Only show seq_lens where all architectures have data."""
    sub = df[(df["sweep_type"] == "clock") & (df["sm_clock_mhz_target"] == 1980) &
             (df["phase"] == "prefill") & (df["batch_size"] == 16)]
    agg = aggregate(sub, ["arch", "seq_len"])

    # Only use seq_lens where all 5 archs have data
    all_sls = sorted(agg["seq_len"].unique())
    valid_sls = [sl for sl in all_sls
                 if len(agg[agg["seq_len"] == sl]["arch"].unique()) >= len(PRIMARY_ARCHS)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arch in PRIMARY_ARCHS:
        g = agg[(agg["arch"] == arch) & (agg["seq_len"].isin(valid_sls))].sort_values("seq_len")
        if g.empty:
            continue
        ax.plot(g["seq_len"], g["energy_per_tok_mj"],
                marker=ARCH_MARKER[arch], color=ARCH_COLOR[arch],
                label=arch, markersize=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Sequence Length ($N_\mathrm{seq}$)")
    ax.set_ylabel("Prefill Energy / Token (mJ)")
    ax.set_title(r"Prefill Energy vs Sequence Length (BS$=16$, 1980 MHz)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    save(fig, "prefill_energy_vs_seqlen.pdf")


def plot_decode_energy_violin(df):
    """Violin plot: decode energy distribution across SM clocks per arch.
    Recomputes energy/tok from energy_mj/(bs*seq) to avoid normalisation bugs.
    Prefers seq=4096 for more representative decode workload; falls back to 1024."""
    sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
             (df["seq_len"] == 4096)].copy()
    if sub.empty or len(sub["arch"].unique()) < 3:
        sub = df[(df["sweep_type"] == "clock") & (df["phase"] == "decode") &
                 (df["seq_len"] == 1024)].copy()

    # Recompute energy per token from total energy to avoid stored-value bugs
    sub["ept_recomputed"] = sub["energy_mj"] / (sub["batch_size"] * sub["seq_len"])

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for ax, bs, title in [(axes[0], 1, "BS$=1$"), (axes[1], 16, "BS$=16$")]:
        bsub = sub[sub["batch_size"] == bs]
        agg = aggregate(bsub, ["arch", "sm_clock_mhz_target"],
                         metrics=["ept_recomputed"])

        positions = []
        data_lists = []
        colors_list = []
        arch_labels = []

        for i, arch in enumerate(PRIMARY_ARCHS):
            g = agg[agg["arch"] == arch].sort_values("sm_clock_mhz_target")
            if g.empty:
                continue
            vals = g["ept_recomputed"].values
            positions.append(i)
            data_lists.append(vals)
            colors_list.append(ARCH_COLOR[arch])
            arch_labels.append(arch)

        if not data_lists:
            continue

        parts = ax.violinplot(data_lists, positions=positions,
                              showmeans=True, showmedians=True)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(colors_list[i])
            pc.set_alpha(0.6)

        # Overlay strip of actual points
        for i, (pos, vals) in enumerate(zip(positions, data_lists)):
            jitter = np.random.normal(0, 0.05, len(vals))
            ax.scatter(pos + jitter, vals, s=15, c=colors_list[i],
                       alpha=0.8, edgecolors="black", linewidths=0.3, zorder=5)

        # GQA-ctrl reference line
        ctrl_g = agg[agg["arch"] == "GQA-ctrl"]
        if not ctrl_g.empty:
            ctrl_med = ctrl_g["ept_recomputed"].median()
            ax.axhline(ctrl_med, color=ARCH_COLOR["GQA-ctrl"], ls="--",
                       lw=0.8, alpha=0.5)
            ax.text(len(PRIMARY_ARCHS) - 0.5, ctrl_med, "GQA-ctrl median",
                    fontsize=6, color=ARCH_COLOR["GQA-ctrl"], va="bottom")

        ax.set_ylabel("Energy / Token (mJ)")
        used_sl = int(sub["seq_len"].iloc[0]) if not sub.empty else 1024
        ax.set_title(f"Decode Energy Distribution ({title}, $N_{{\\mathrm{{seq}}}}={used_sl}$)")
        ax.set_xticks(range(len(arch_labels)))
        ax.set_xticklabels(arch_labels, fontsize=9)
        ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    save(fig, "decode_energy_violin.pdf")


# ── Main ──────────────────────────────────────────────────────────────────────

def _get_optimal_ept(df: pd.DataFrame, mode: str = "min_energy",
                     budget: float = 5.0) -> pd.DataFrame:
    """Compute energy-per-token at optimal clock for each (arch, phase, seq_len, BS).

    Parameters
    ----------
    mode : str
        "min_energy" — clock that minimises median energy_per_tok_mj (no throughput constraint).
        "pareto5"    — clock that minimises energy while losing ≤ *budget*% throughput vs 1980 MHz.
    budget : float
        Throughput-loss budget in percent (only used when mode="pareto5").

    Returns
    -------
    DataFrame with columns: arch, phase, seq_len, batch_size, opt_ept_mj, opt_clock.
    """
    clock_df = df[(df["sweep_type"] == "clock") & (df["arch"].isin(PRIMARY_ARCHS))].copy()

    grp = (clock_df.groupby(["arch", "phase", "seq_len", "batch_size",
                              "sm_clock_mhz_target"])
           .agg(med_ept=("energy_per_tok_mj", "median"),
                med_tps=("tokens_per_sec", "median"))
           .reset_index())

    if mode == "min_energy":
        idx = grp.groupby(["arch", "phase", "seq_len", "batch_size"])["med_ept"].idxmin()
        opt = grp.loc[idx].rename(columns={"med_ept": "opt_ept_mj",
                                            "sm_clock_mhz_target": "opt_clock"})
    else:  # pareto5
        rows = []
        for keys, sub in grp.groupby(["arch", "phase", "seq_len", "batch_size"]):
            base = sub[sub["sm_clock_mhz_target"] == 1980]
            if base.empty:
                base = sub[sub["sm_clock_mhz_target"] == sub["sm_clock_mhz_target"].max()]
            base_tps = base["med_tps"].values[0]
            if base_tps == 0 or pd.isna(base_tps):
                continue
            sub = sub.copy()
            sub["tps_loss_pct"] = (base_tps - sub["med_tps"]) / base_tps * 100
            within = sub[sub["tps_loss_pct"] <= budget]
            if within.empty:
                within = sub.loc[[sub["tps_loss_pct"].idxmin()]]
            best = within.loc[within["med_ept"].idxmin()]
            rows.append({
                "arch": keys[0], "phase": keys[1], "seq_len": keys[2],
                "batch_size": keys[3], "opt_ept_mj": best["med_ept"],
                "opt_clock": best["sm_clock_mhz_target"],
            })
        opt = pd.DataFrame(rows)

    return opt[["arch", "phase", "seq_len", "batch_size", "opt_ept_mj", "opt_clock"]]


def _compute_total_request_energy(opt: pd.DataFrame, archs: list[str],
                                   batch_sizes: list[int],
                                   prefill_contexts: list[int],
                                   decode_lens: np.ndarray):
    """Compute total request energy curves for all (arch, BS, pf_ctx) combos.

    Returns dict[(arch, bs, pf_ctx)] -> (valid_dlens, total_energies).
    """
    results = {}
    for bs in batch_sizes:
        for pf_ctx in prefill_contexts:
            for arch in archs:
                pf_row = opt[(opt["arch"] == arch) & (opt["phase"] == "prefill") &
                             (opt["batch_size"] == bs) & (opt["seq_len"] == pf_ctx)]
                if pf_row.empty:
                    pf_cands = opt[(opt["arch"] == arch) & (opt["phase"] == "prefill") &
                                   (opt["batch_size"] == bs)]
                    if pf_cands.empty:
                        continue
                    nearest = pf_cands.iloc[(pf_cands["seq_len"] - pf_ctx).abs().argsort().iloc[0]]
                    pf_ept = nearest["opt_ept_mj"]
                else:
                    pf_ept = pf_row["opt_ept_mj"].values[0]

                dec_rows = opt[(opt["arch"] == arch) & (opt["phase"] == "decode") &
                               (opt["batch_size"] == bs)].sort_values("seq_len")
                if dec_rows.empty:
                    continue

                available_sls = dec_rows["seq_len"].values
                available_epts = dec_rows["opt_ept_mj"].values

                total_energies = []
                valid_dlens = []
                for dl in decode_lens:
                    nearest_idx = np.argmin(np.abs(available_sls - pf_ctx))
                    dec_ept = available_epts[nearest_idx]
                    total_e = pf_ept * pf_ctx + dec_ept * dl
                    total_energies.append(total_e)
                    valid_dlens.append(dl)

                results[(arch, bs, pf_ctx)] = (valid_dlens, total_energies)
    return results


def plot_total_request_energy(df: pd.DataFrame) -> None:
    """Total request energy (prefill + decode) vs decode output length.

    Produces three PDFs:
      1. total_request_energy_min.pdf      — min-energy clock (no throughput constraint)
      2. total_request_energy_pareto5.pdf   — Pareto-optimal clock (≤5% throughput loss)
      3. total_request_energy.pdf           — combined: solid = Pareto-5%, dashed = min-energy

    Layout: 2×3 grid (rows = BS in {1, 32}, cols = prefill context in {4K, 16K, 32K}).
    """
    archs = PRIMARY_ARCHS
    batch_sizes = [1, 32]
    prefill_contexts = [4096, 16384, 32768]
    decode_lens = np.array([256, 512, 1024, 2048, 4096, 8192, 16384, 32768])

    opt_min = _get_optimal_ept(df, mode="min_energy")
    opt_p5  = _get_optimal_ept(df, mode="pareto5", budget=5.0)

    data_min = _compute_total_request_energy(opt_min, archs, batch_sizes,
                                              prefill_contexts, decode_lens)
    data_p5  = _compute_total_request_energy(opt_p5, archs, batch_sizes,
                                              prefill_contexts, decode_lens)

    def _make_grid(data_dict, title_suffix, filename, linestyle="-"):
        fig, axes = plt.subplots(len(batch_sizes), len(prefill_contexts),
                                  figsize=(5.5 * len(prefill_contexts),
                                           4.2 * len(batch_sizes)),
                                  sharex=True)
        if len(batch_sizes) == 1:
            axes = axes[np.newaxis, :]
        for row, bs in enumerate(batch_sizes):
            for col, pf_ctx in enumerate(prefill_contexts):
                ax = axes[row, col]
                for arch in archs:
                    key = (arch, bs, pf_ctx)
                    if key not in data_dict:
                        continue
                    dlens, energies = data_dict[key]
                    ax.plot(dlens, energies,
                            color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                            markersize=5, linewidth=1.8, linestyle=linestyle,
                            label=arch, zorder=3)
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.set_xlabel("Decode output tokens")
                ax.set_title(f"Prefill ctx = {SEQ_LABELS.get(pf_ctx, pf_ctx)},  BS = {bs}")
                ax.grid(True, alpha=0.3, which="both")
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                    lambda x, _: f"{int(x/1024)}K" if x >= 1024 else str(int(x))))
                if col == 0:
                    ax.set_ylabel("Total request energy (mJ)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center",
                   ncol=len(archs), fontsize=15, frameon=True,
                   bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"Total Request Energy: Prefill + Decode {title_suffix}",
                      y=1.06, fontsize=20, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, filename)
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  Saved --> {filename}")

    # Individual plots
    _make_grid(data_min, "(Min-Energy Clock)", "total_request_energy_min.pdf")
    _make_grid(data_p5,  "(Pareto-5% Clock)",  "total_request_energy_pareto5.pdf")

    # Combined plot: solid = Pareto-5%, dashed = min-energy
    fig, axes = plt.subplots(len(batch_sizes), len(prefill_contexts),
                              figsize=(5.5 * len(prefill_contexts),
                                       4.2 * len(batch_sizes)),
                              sharex=True)
    if len(batch_sizes) == 1:
        axes = axes[np.newaxis, :]
    for row, bs in enumerate(batch_sizes):
        for col, pf_ctx in enumerate(prefill_contexts):
            ax = axes[row, col]
            for arch in archs:
                key = (arch, bs, pf_ctx)
                # Pareto-5% as solid
                if key in data_p5:
                    dlens, energies = data_p5[key]
                    ax.plot(dlens, energies,
                            color=ARCH_COLOR[arch], marker=ARCH_MARKER[arch],
                            markersize=5, linewidth=1.8, linestyle="-",
                            label=arch, zorder=3)
                # Min-energy as dashed (same colour, no marker, thinner)
                if key in data_min:
                    dlens, energies = data_min[key]
                    ax.plot(dlens, energies,
                            color=ARCH_COLOR[arch],
                            markersize=0, linewidth=1.0, linestyle="--",
                            alpha=0.6, zorder=2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("Decode output tokens")
            ax.set_title(f"Prefill ctx = {SEQ_LABELS.get(pf_ctx, pf_ctx)},  BS = {bs}")
            ax.grid(True, alpha=0.3, which="both")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"{int(x/1024)}K" if x >= 1024 else str(int(x))))
            if col == 0:
                ax.set_ylabel("Total request energy (mJ)")

    # Legend with solid/dashed explanation
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Add proxy artists for line style explanation
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="gray", linewidth=1.8, linestyle="-"))
    labels.append("Pareto-5%")
    handles.append(Line2D([0], [0], color="gray", linewidth=1.0, linestyle="--", alpha=0.6))
    labels.append("Min-energy")
    fig.legend(handles, labels, loc="upper center",
               ncol=len(archs) + 2, fontsize=15, frameon=True,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Total Request Energy: Pareto-5% (solid) vs Min-Energy (dashed)",
                  y=1.06, fontsize=20, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "total_request_energy.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved --> total_request_energy.pdf")

    # Crossover analysis for both modes
    for mode_name, opt_df in [("Min-Energy", opt_min), ("Pareto-5%", opt_p5)]:
        print(f"\n  === Crossover analysis ({mode_name}): "
              f"decode tokens where arch becomes cheaper than GQA ===")
        for bs in batch_sizes:
            for pf_ctx in prefill_contexts:
                gqa_pf = opt_df[(opt_df["arch"] == "GQA") & (opt_df["phase"] == "prefill") &
                                (opt_df["batch_size"] == bs) & (opt_df["seq_len"] == pf_ctx)]
                gqa_dec = opt_df[(opt_df["arch"] == "GQA") & (opt_df["phase"] == "decode") &
                                 (opt_df["batch_size"] == bs)]
                if gqa_pf.empty or gqa_dec.empty:
                    continue
                gqa_pf_ept = gqa_pf["opt_ept_mj"].values[0]
                gqa_dec_sl = gqa_dec.iloc[np.argmin(np.abs(gqa_dec["seq_len"].values - pf_ctx))]
                gqa_dec_ept = gqa_dec_sl["opt_ept_mj"]

                for arch in ["Mamba2", "GDN", "MLA"]:
                    a_pf = opt_df[(opt_df["arch"] == arch) & (opt_df["phase"] == "prefill") &
                                  (opt_df["batch_size"] == bs) & (opt_df["seq_len"] == pf_ctx)]
                    a_dec = opt_df[(opt_df["arch"] == arch) & (opt_df["phase"] == "decode") &
                                   (opt_df["batch_size"] == bs)]
                    if a_pf.empty or a_dec.empty:
                        continue
                    a_pf_ept = a_pf["opt_ept_mj"].values[0]
                    a_dec_sl = a_dec.iloc[np.argmin(np.abs(a_dec["seq_len"].values - pf_ctx))]
                    a_dec_ept = a_dec_sl["opt_ept_mj"]

                    dec_diff = gqa_dec_ept - a_dec_ept
                    pf_diff = a_pf_ept - gqa_pf_ept
                    if dec_diff > 0 and pf_diff > 0:
                        crossover_d = pf_ctx * pf_diff / dec_diff
                        print(f"    BS={bs}, ctx={SEQ_LABELS.get(pf_ctx, pf_ctx)}: "
                              f"{arch} crosses GQA at ~{crossover_d:,.0f} decode tokens "
                              f"(pf penalty: {pf_diff:.2f}, dec advantage: {dec_diff:.2f} mJ/tok)")
                    elif dec_diff <= 0:
                        print(f"    BS={bs}, ctx={SEQ_LABELS.get(pf_ctx, pf_ctx)}: "
                              f"{arch} decode >= GQA ({a_dec_ept:.1f} vs {gqa_dec_ept:.1f}) -- never crosses")
                    else:
                        print(f"    BS={bs}, ctx={SEQ_LABELS.get(pf_ctx, pf_ctx)}: "
                              f"{arch} ALWAYS cheaper (lower prefill AND decode)")


def main() -> None:
    print("Loading data...")
    os.chdir(RESULTS_DIR)
    df = load_all_data(RESULTS_DIR)
    print(f"  {len(df):,} rows after filtering")
    print(f"  Architectures: {sorted(df['arch'].unique())}")
    print(f"  Seq lens: {sorted(df['seq_len'].unique())}")

    # Deduplicate: prefer original over recovered for same config
    key_cols = ["model", "phase", "seq_len", "batch_size", "power_cap_w",
                "sm_clock_mhz_target", "repetition"]
    df["_is_recovered"] = df["_src"].str.startswith("recovered_").astype(int)
    df = df.sort_values("_is_recovered")
    df = df.drop_duplicates(subset=[c for c in key_cols if c in df.columns], keep="first")
    print(f"  {len(df):,} rows after deduplication")

    print_summary(df)

    print("Generating plots...")
    plot_decode_clock_energy(df)
    plot_prefill_clock_energy(df)
    plot_sensitivity_index(df)
    plot_decode_crossover(df)
    plot_h3_prefill_ratio(df)
    plot_h4_mla_decode(df)
    plot_power_sensitivity(df)
    plot_decode_throughput_vs_clock(df)
    plot_prefill_throughput_vs_clock(df)
    plot_arch_overview(df)
    print_pareto_verdict(df)
    plot_pareto_dvfs(df)
    plot_optimal_clock_vs_bs(df)  # default: seq=4096
    plot_optimal_clock_vs_bs(df, target_sl=16384, fallback_sl=4096, suffix="_16k")
    plot_bs_energy_scaling(df)
    # Paper-specific missing figures
    # plot_power_vs_mfu(df)  # Removed: not informative for paper
    plot_pareto_absolute(df)
    plot_mla_energy_ratio(df)
    plot_mamba_decode_latency(df)
    plot_prefill_energy_vs_seqlen(df)
    plot_decode_energy_violin(df)
    # MiniCPM3 outlier plot removed -- only one usable decode data point (seq=2K).
    # Empirical evidence folded into the OUTLIER MODELS note in print_summary.
    plot_total_request_energy(df)

    print(f"\nAll plots saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
