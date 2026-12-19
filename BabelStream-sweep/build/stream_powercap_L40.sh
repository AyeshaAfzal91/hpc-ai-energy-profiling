#!/bin/bash -l
#SBATCH --job-name=BabelStream
#SBATCH --nodes=1
#SBATCH -w genoa2
#SBATCH --reservation=powerbench-GPU
#SBATCH --time=23:59:00
#SBATCH --output=BabelStreamA100-%j.out
#SBATCH --export=ALL

# === Load CUDA module ===
module load cuda

export CUDA_VISIBLE_DEVICES=0

# Validate power limit
if [ -z "$POWER_LIMIT" ]; then
    echo "ERROR: POWER_LIMIT not set!"
    exit 1
fi

# === Benchmark configuration ===
ARRAYSIZE=150994944  # 1.5B elements
NTIMES=10000
GPUTEST=/home/vault/ihpc/ihpc040h/GROMACS/BabelStream/build/cuda-stream

# === Validate array size ===
if (( ARRAYSIZE % 1024 != 0 )); then
    echo "ERROR: ARRAYSIZE must be a multiple of 1024"
    exit 1
fi

# === Setup output directory ===
cat /proc/cpuinfo
DATE=$(date +%Y%m%d)
HOSTNAME=L40-$(hostname -s)
OUTDIR=${HOSTNAME}-PowerCAP${POWER_LIMIT}W-ID${SLURM_JOB_ID}
mkdir -p $OUTDIR
cd $OUTDIR

# === Set power limit ===
sudo -n /usr/bin/nvidia-smi --power-limit=${POWER_LIMIT}

# === Optional: fan/power info ===
sudo /usr/sbin/ipmi-sensors --sensor-types=Fan,Power_Supply,Current

# === Power logging ===
nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 \
  --query-gpu=timestamp,power.draw,utilization.gpu \
  --format=csv > BabelStream_${POWER_LIMIT}_${HOSTNAME}_powerlog.csv &
POWER_PID=$!

# === Run benchmark ===
$GPUTEST -s $ARRAYSIZE -n $NTIMES --csv > BabelStream_${POWER_LIMIT}_${HOSTNAME}_output.csv 2>&1

echo "End: $(date) / $(date +%s)"

kill $POWER_PID
sleep 5

