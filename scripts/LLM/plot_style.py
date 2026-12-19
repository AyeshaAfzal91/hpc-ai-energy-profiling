"""
Shared publication-quality plot style for all figures.
Import at the top of every plotting script:
    from plot_style import apply_style, shorten_label, ARCH_COLOR, ARCH_MARKER, ARCH_HATCH
"""
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Computer Modern Sans Serif throughout ────────────────────────────────────
def apply_style():
    """Call once at module load to set publication rcParams."""
    # Suppress benign cmss10/STIXGeneral glyph-embedding warnings from PDF backend
    warnings.filterwarnings("ignore", message=".*[Gg]lyph.*", category=UserWarning)
    plt.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  ["cmss10", "Computer Modern Sans Serif", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": False,
        "axes.unicode_minus": False,
        # sizes
        "font.size":        13,
        "axes.titlesize":   14,
        "axes.labelsize":   13,
        "xtick.labelsize":  12,
        "ytick.labelsize":  12,
        "legend.fontsize":  11,
        # grid
        "axes.grid":        True,
        "grid.alpha":       0.25,
        "grid.linewidth":   0.4,
        # lines / markers
        "lines.linewidth":  1.2,
        "lines.markersize": 5,
        # saving
        "savefig.dpi":      200,
        "savefig.bbox":     "tight",
        "savefig.pad_inches": 0.05,
    })

# ── Colour / marker / hatch palette (consistent across all figures) ──────────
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
    "GQA": "o", "GDN": "s", "Mamba2": "^",
    "GQA-ctrl": "D", "MLA": "P", "MiniCPM3": "x",
    "Qwen3-14B": "h", "DSV2-Lite": "*",
}

ARCH_HATCH = {
    "GQA": "",  "GDN": "//",  "Mamba2": "\\\\",
    "GQA-ctrl": "..", "MLA": "xx",
}

# ── Label shortening (remove long HF paths / model IDs) ─────────────────────
_LABEL_MAP = {
    "/hnvme/workspace/ihpc125h-model/dense/models/minitron-4b-width-mla":
        "Minitron-4B (MLA)",
    "nvidia/Llama-3.1-Minitron-4B-Width-Base":
        "Minitron-4B (GQA)",
    "Qwen/Qwen3-4B":       "Qwen3-4B (GQA)",
    "Qwen/Qwen3.5-4B":     "Qwen3.5-4B (GDN)",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16":
        "Nemotron-Nano-4B (Mamba2)",
    "openbmb/MiniCPM3-4B":  "MiniCPM3-4B",
    "Qwen/Qwen3-14B":       "Qwen3-14B",
    "deepseek-ai/DeepSeek-V2-Lite": "DSV2-Lite",
}

def shorten_label(label: str) -> str:
    """Replace long HuggingFace model paths with short publication names."""
    s = str(label)
    for long, short in _LABEL_MAP.items():
        s = s.replace(long, short)
    return s
