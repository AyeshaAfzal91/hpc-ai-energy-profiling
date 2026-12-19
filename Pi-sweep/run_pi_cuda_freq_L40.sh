#!/bin/bash -l
#SBATCH --job-name=PiCUDA
#SBATCH --nodes=1
#SBATCH -w genoa2           # adjust node if needed
#SBATCH --reservation=powerbench-GPU
#SBATCH --time=23:59:00
#SBATCH --output=PiCUDA-%j.out
#SBATCH --export=ALL

export MODULESHOME=/apps/modules/5.1.1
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

# Setup output directory
DATE=$(date +%Y%m%d)
HOSTNAME=L40-$(hostname -s)
OUTDIR=${HOSTNAME}-PiCUDA-Freq${FREQ_TAG}W-ID${SLURM_JOB_ID}
mkdir -p $OUTDIR
cd $OUTDIR

# === Set GPU clocks ===
 echo "Setting GPU clocks to MEM=$GPU_MEM_CLOCK, GRAPHICS=$GPU_GRAPHICS_CLOCK"
 sudo /usr/bin/nvidia-smi --applications-clocks=$CLOCK_REF

# Start power logging in background
nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 \
  --query-gpu=timestamp,power.draw,utilization.gpu \
  --format=csv > pi_cuda_${FREQ_TAG}_${HOSTNAME}_powerlog.csv &
POWER_PID=$!

# Run benchmark (adjust path to your executable if needed)
/home/vault/ihpc/ihpc040h/GROMACS/Pi_cuda/pi_cuda > pi_cuda_${FREQ_TAG}_${HOSTNAME}_output.txt 2>&1

# Cleanup power logging
kill $POWER_PID
sleep 5

