#!/bin/bash -l
#SBATCH --job-name=PiCUDA
#SBATCH --nodes=1
#SBATCH -w genoa2
#SBATCH --reservation=powerbench-GPU
#SBATCH --time=23:59:00
#SBATCH --output=PiCUDA-%j.out
#SBATCH --export=ALL

export MODULESHOME=/apps/modules/5.1.1
module load cuda

export CUDA_VISIBLE_DEVICES=0

# Validate POWER_LIMIT
if [ -z "$POWER_LIMIT" ]; then
    echo "ERROR: POWER_LIMIT not set!"
    exit 1
fi

# Setup output directory
DATE=$(date +%Y%m%d)
HOSTNAME=L40-$(hostname -s)
OUTDIR=${HOSTNAME}-PiCUDA-PowerCAP${POWER_LIMIT}W-ID${SLURM_JOB_ID}
mkdir -p $OUTDIR
cd $OUTDIR

# Set GPU power cap
sudo -n nvidia-smi --power-limit=${POWER_LIMIT}

# Start power logging in background
nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 \
  --query-gpu=timestamp,power.draw,utilization.gpu \
  --format=csv > pi_cuda_${POWER_LIMIT}_${HOSTNAME}_powerlog.csv &
POWER_PID=$!

# Run benchmark (adjust path to your executable if needed)
/home/vault/ihpc/ihpc040h/GROMACS/Pi_cuda/pi_cuda > pi_cuda_${POWER_LIMIT}_${HOSTNAME}_output.txt 2>&1

# Cleanup power logging
kill $POWER_PID
sleep 5

