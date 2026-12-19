# CP049 figure data

Data and scripts behind the four figures of "The Illusion of Power Capping in LLM Decode: A Phase-Aware
Energy Characterisation Across Attention Architectures" (PPAM 2026, submission 49, camera-ready).
One NVIDIA H200, vLLM, five 4B models: Qwen3-4B (GQA), Qwen3.5-4B (GDN), Nemotron-Nano-4B (Mamba2),
Minitron-4B (GQA-ctrl) and its MLA conversion (MLA).

## Redraw

    python3 scripts/reproduce.py                 # writes redrawn/*.pdf and *.png
    python3 scripts/reproduce.py --raw           # Figs 2-3 re-loaded from the raw CSVs (see "Duplicate runs")

Environment used to verify: the cluster image vllm_26.03.sif, Python 3.12.3, matplotlib 3.10.8,
pandas 3.0.2, numpy 2.1.0. The plot style uses the Computer Modern Sans font (cmss10) bundled with matplotlib.

## Figures, scripts, data

| figure | file | script | data |
|---|---|---|---|
| 1a, 1b roofline (decode, prefill) | figures/CP049_fig1a.pdf, fig1b | scripts/ncu_vllm/plot_roofline_vllm.py | data/ncu_vllm/*_raw.csv (Nsight Compute exports of one vLLM engine step per model and phase); derived/roofline_vllm_summary.csv is the script's per-class summary |
| 2a, 2b energy-optimal clock heatmaps (4K, 16K) | fig2a, fig2b | scripts/fig_heatmaps.py | data/derived/fig2_fig3_decode_rows.csv, drawn from data/results/{decode,power_decode}_*.csv |
| 3 decode Pareto, SM clock vs power cap | fig3 | scripts/fig_pareto_decode.py | same as Fig 2 |
| 4 total request energy (BS=32) | fig4 | scripts/fig_total_request.py | data/results_v2/prefill_v2/prefill_v2_*.csv (prefill, distinct prompts) + data/results/decode_*.csv (decode clock sweeps) |

- `data/results/decode_<model>.csv`: SM clock sweeps (390-1980 MHz) at the default 700 W limit.
- `data/results/power_decode_<model>.csv`: power-limit sweeps (280-700 W) at the default clock.
- One row is one measured run (model, phase, sequence length, batch size, setting, repetition).

Tables 1 and 2 (decode clock policy, power limit against actual clock and power) come from the same decode rows:
`python3 scripts/tables.py` recomputes both into data/derived/table1_policy.csv and table2_powercap.csv.

Helper modules: plot_hypothesis_tests.py (loader `load_all_data`, sweep points), regen_prefill_figures_v2.py
(Fig 4 loaders), plot_style.py. All scripts are the versions that drew the camera-ready figures,
unchanged; reproduce.py only redirects their absolute cluster paths to `data/`.

## Measurement harnesses

- Prefill numbers (Fig 4) come only from the corrected prefill harness (`prefill_v2`, distinct prompts per
  request). The first prefill harness sent the same prompt to every request of a batch, so the vLLM prefix cache
  served all but the first prefill from cache; none of its data is in this pack.
- Decode numbers (Figs 2-4, clock and power-limit sweeps) come from the decode harness (`profile_decode.py`). It
  sends a one-token prompt and generates the full output with `ignore_eos`, so the prefix cache has nothing to
  share: vLLM caches only full KV blocks, and each request computes every generated token. The prefill fix does
  not change these numbers, and no second decode set exists.

## Verification (2026-12-10)

- The pack redraws all six figure files pixel-identically to a redraw from the full input set the published
  scripts read (all 189 result CSVs of the measurement campaign).
- Figs 1a, 1b and 4 are also pixel-identical to the published PDFs (rasterised at 100 dpi).
- Figs 2a, 2b and 3 have the same text layer as the published PDFs: every cell value, label and tick. Their
  raster differs by sub-pixel layout shifts (the bounding box is 2-3 px smaller), from the rendering
  environment, not the data.
- The 10 result files are byte-identical to the campaign originals; checksums in MANIFEST.sha256.

## Duplicate runs

- `decode_qwen3-4b.csv` and `decode_minitron-4b-gqa.csv` hold 40 configurations measured twice (110 rows): the
  same model, sequence length, batch size, clock and repetition. A rerun was appended to the file.
- The figure loaders keep one row per configuration with an unstable sort followed by `drop_duplicates`. Which
  run survives therefore depends on the full set of files loaded.
- `data/derived/fig2_fig3_decode_rows.csv` holds the 6,346 decode rows that the published load kept, with the
  source file in `_src`. reproduce.py draws Figs 2 and 3 from it.
- Re-loading only the 10 raw files (`--raw`) keeps the same configurations but resolves 15 of the duplicate
  pairs the other way. That moves 4 Fig 3 points, all at 1024 output tokens and 1980 MHz, by 0.1-2.2 %
  (largest: GQA-ctrl, BS=1). Fig 2 is unchanged.

## Tables against the camera-ready text

- Table 2 reproduces in every cell (the GQA median at 700 W is 214.5 W, printed as 215 W).
- Table 1 reproduces in every cell. Five of its energy savings (GQA-ctrl BS=1 and BS=16, GDN BS=16, Mamba2 BS=1
  and BS=16) had been carried over from the table of the submitted version and were corrected to these data on
  2026-12-11.

## Not included

- Other models of the campaign (MiniCPM3-4B, DeepSeek-V2-Lite, Qwen3-14B).
- The prefill clock and power sweeps of the first harness: those prompts were prefix-cache hits, and the paper
  does not use them.
- Nsight Compute report files (.ncu-rep).
