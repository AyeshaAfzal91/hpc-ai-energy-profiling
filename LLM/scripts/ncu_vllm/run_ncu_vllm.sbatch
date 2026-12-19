#!/bin/bash -l
# NCU roofline profile of ONE vLLM engine step (see profile_ncu_vllm.py).
#
# Conditions match the energy measurements' defaults: vLLM 0.17.1 (NGC 26.03)
# eager mode, FlashAttention-3, no clock lock (--clock-control none keeps
# NCU from locking clocks itself), the node's default power limit.  No sudo.
#
# Counters are collected explicitly instead of --set roofline: per kernel we
# get counted tensor/CUDA-core ops, DRAM bytes, duration and the SM clock the
# kernel actually ran at, so the plot needs no scaling to an assumed peak.
#
#   sbatch --export=ALL,MODEL_KEY=qwen3-4b,PHASE=decode,SEQ_LEN=1024 run_ncu_vllm.sbatch
#
#SBATCH --job-name=ncu_vllm
#SBATCH --partition=preempt
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --requeue
# /hnvme is over its file-count quota: nothing in this job may create files there.
#SBATCH --output=/home/hpc/ihpc/ihpc125h/ncu_vllm_logs/%j_%x.out
#SBATCH --error=/home/hpc/ihpc/ihpc125h/ncu_vllm_logs/%j_%x.out
set -uo pipefail
# bash -l loads ~/.bash_profile, which points HF_HUB_CACHE at /anvme (not
# mounted on compute nodes); the --env flags below override it.

ROOT=/hnvme/workspace/ihpc125h-model
DENSE=$ROOT/dense
HERE=$DENSE/illusion_revision/ncu_vllm
SIF=$DENSE/vllm_26.03.sif
CUDA_ROOT=/apps/SPACK/0.23.0/opt/linux-almalinux9-zen4/gcc-11.4.1/cuda-13.0.2-qm2yxli4kqp6qriu54wqrvwkkdoxdr4f
NCU=$CUDA_ROOT/bin/ncu
OUT=${OUT:-$HOME/ncu_vllm_results}
FAKEHOME=$HOME/ncu_fakehome
mkdir -p "$OUT" "$HOME/ncu_vllm_logs" "$FAKEHOME"

MODEL_KEY=${MODEL_KEY:?}; PHASE=${PHASE:?}; SEQ_LEN=${SEQ_LEN:?}; BATCH_SIZE=${BATCH_SIZE:-1}
EXTRA=${EXTRA:-}
case "$MODEL_KEY" in
  qwen3-4b)         MODEL=Qwen/Qwen3-4B ;;
  minitron-4b-gqa)  MODEL=nvidia/Llama-3.1-Minitron-4B-Width-Base ;;
  minitron-4b-mla)  MODEL=$DENSE/models/minitron-4b-width-mla ;;
  qwen35-4b)        MODEL=Qwen/Qwen3.5-4B ;;
  nemotron-nano-4b) MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 ;;
  *) echo "unknown MODEL_KEY $MODEL_KEY"; exit 1 ;;
esac
TAG=${MODEL_KEY}_${PHASE}_s${SEQ_LEN}_bs${BATCH_SIZE}

METRICS=$(paste -sd, <<'EOF'
gpu__time_duration.sum
sm__cycles_elapsed.avg.per_second
dram__cycles_elapsed.avg.per_second
dram__bytes_read.sum
dram__bytes_write.sum
dram__bytes.sum.peak_sustained
sm__ops_path_tensor_src_bf16_dst_fp32.sum
sm__ops_path_tensor_src_bf16_dst_fp32.sum.peak_sustained
sm__ops_path_tensor_src_fp16.sum
sm__ops_path_tensor_src_tf32_dst_fp32.sum
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum
smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
smsp__sass_thread_inst_executed_op_hfma_pred_on.sum
smsp__sass_thread_inst_executed_op_hadd_pred_on.sum
smsp__sass_thread_inst_executed_op_hmul_pred_on.sum
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
EOF
)

echo "== $TAG  job=$SLURM_JOB_ID  node=$(hostname)  restart=${SLURM_RESTART_COUNT:-0}"
q() { nvidia-smi --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.sm,clocks.max.sm,clocks.mem,clocks_throttle_reasons.active --format=csv; }
echo "-- GPU state before"; q

apptainer exec --nv \
  --bind $ROOT:$ROOT --bind $CUDA_ROOT:$CUDA_ROOT:ro \
  --home $FAKEHOME \
  --env HF_HOME=$ROOT/.cache/huggingface --env HF_HUB_OFFLINE=1 \
  --env HF_HUB_CACHE=$ROOT/.cache/huggingface/hub \
  --env TRANSFORMERS_CACHE=$ROOT/.cache/huggingface/hub \
  --env TRANSFORMERS_OFFLINE=1 --env VLLM_LOGGING_LEVEL=INFO \
  --env HF_MODULES_CACHE=/tmp/ncu_hf_modules --env XDG_CACHE_HOME=/tmp/ncu_xdg \
  --env TRITON_CACHE_DIR=/tmp/ncu_triton --env VLLM_CACHE_ROOT=/tmp/ncu_vllm_cache \
  --env TORCHINDUCTOR_CACHE_DIR=/tmp/ncu_inductor --env TMPDIR=/tmp \
  "$SIF" \
  "$NCU" --clock-control none --profile-from-start off \
         --metrics "$METRICS" --export "$OUT/$TAG" --force-overwrite \
  python3 "$HERE/profile_ncu_vllm.py" --model "$MODEL" --phase "$PHASE" \
          --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE" $EXTRA
RC=$?
echo "-- GPU state after"; q
echo "rc=$RC"

if [[ -f "$OUT/$TAG.ncu-rep" ]]; then
  "$NCU" --import "$OUT/$TAG.ncu-rep" --csv --page raw > "$OUT/${TAG}_raw.csv" 2>/dev/null
  echo "kernels profiled: $(( $(wc -l < "$OUT/${TAG}_raw.csv") - 2 ))"
fi
