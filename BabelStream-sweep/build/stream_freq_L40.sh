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

# === Validate CLOCK_REF ===
if [ -z "$CLOCK_REF" ]; then
    echo "ERROR: CLOCK_REF not set!"
    exit 1
fi

# === Parse GPU clock settings ===
 GPU_MEM_CLOCK="${CLOCK_REF%%,*}"
 GPU_GRAPHICS_CLOCK="${CLOCK_REF#*,}"
 FREQ_TAG="${GPU_MEM_CLOCK}-${GPU_GRAPHICS_CLOCK}"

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
OUTDIR=Host${HOSTNAME}-Freq${FREQ_TAG}-ID${SLURM_JOB_ID}
mkdir -p $OUTDIR
cd $OUTDIR

# === Set GPU clocks ===
 echo "Setting GPU clocks to MEM=$GPU_MEM_CLOCK, GRAPHICS=$GPU_GRAPHICS_CLOCK"
 sudo /usr/bin/nvidia-smi --applications-clocks=$CLOCK_REF

# === Optional: fan/power info ===
sudo /usr/sbin/ipmi-sensors --sensor-types=Fan,Power_Supply,Current

# === Power logging ===
nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 \
  --query-gpu=timestamp,power.draw,utilization.gpu \
  --format=csv > BabelStream_${FREQ_TAG}_${HOSTNAME}_powerlog.csv &
POWER_PID=$!

# === Run benchmark ===
$GPUTEST -s $ARRAYSIZE -n $NTIMES --csv > BabelStream_${FREQ_TAG}_${HOSTNAME}_output.csv 2>&1

echo "End: $(date) / $(date +%s)"

kill $POWER_PID
sleep 5

