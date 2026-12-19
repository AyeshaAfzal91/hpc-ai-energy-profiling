#!/bin/bash -l
#SBATCH --job-name=defA40
#SBATCH --nodes=1
#SBATCH --gres=gpu:a40:1
#SBATCH --time=02:00:00
#SBATCH --output=defA40-%j.out
#SBATCH --export=ALL
# Default-clock, default-power-limit run on A40: 6 benchmarks, one run each, full telemetry (no sudo needed).
# Usage: sbatch run_gromacs_default_A40.sh <run-name>

# === Load modules ===
#module load gromacs/2024.4-gcc11.2.0-mkl-cuda # for alex old that doesnt exist anymore
module load gromacs/2024.6-gcc11.5.0-mkl-cuda # similar version
#module load gromacs/2026.1-gcc11.5.0-mkl-cuda # newer version that works

# === GROMACS GPU environment settings ===
export GMX_GPU_PME_DECOMPOSITION=1
export GMX_USE_GPU_BUFFER_OPS=1
export GMX_DISABLE_GPU_TIMING=1
export GMX_ENABLE_DIRECT_GPU_COMM=1
export CUDA_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=nvidia GPU=A40 TDP=300

# Fixed 5-min runs; -resethway: GROMACS times only the second half (no setup/PME tuning), the power window is matched to it
export MAXH=0.083
NTOMP=${SLURM_CPUS_PER_TASK:-16}
export OPTIONS="-nsteps -1 -maxh $MAXH -resethway -noconfout -ntomp $NTOMP -bonded gpu -update gpu -pme gpu -nb gpu -ntmpi 1 -pin on -pinstride 1"
export INPUTFILE_LOCATION="$HOME/GROMACS-BAthesis/inputs/"
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh   # submit from the folder with telemetry.sh

mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{
    date
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES GPU_ID=$GPU_ID"
    nvidia-smi -i $GPU_ID -q 2>/dev/null | grep -E "Product Name|Driver Version|CUDA Version|Power Limit"
    gmx --version 2>/dev/null | grep -E "GROMACS version|GPU support"
    echo "OPTIONS=$OPTIONS"
    echo "NV_QUERY=$NV_QUERY"
} >> $OUTROOT/env.txt

BENCHMARKS=(2md_start0 FL_md1_berendsen PI_large_test eag1 rnanvt stmv_pme_nvt)
SETTING=default
VARIANTS=(graph0 graph1)   # use (graph0), (graph1), or (graph0 graph1); graph1 sets GMX_CUDA_GRAPH=1

# === one run per (benchmark, variant) in randomized order (fixed seed, reproducible); finished runs are skipped on restart ===
mapfile -t RUNS < <(for i in "${BENCHMARKS[@]}"; do for V in "${VARIANTS[@]}"; do echo "$i $V"; done; done | shuf --random-source=<(yes 20261210))
trap "telem_stop" EXIT
trap "exit 1" SIGINT SIGTERM
for run in "${RUNS[@]}"; do
    read i V <<< "$run"
    OUTDIR=$OUTROOT/$SETTING; mkdir -p $OUTDIR; cd $OUTDIR
    TAG=${i}_${SETTING}_${V}
    [ -f ${TAG}.done ] && continue
    [ -f "${INPUTFILE_LOCATION}$i.tpr" ] || { echo "ERROR: ${INPUTFILE_LOCATION}$i.tpr not found! Skipping $i."; continue; }
    if [ "$V" = graph1 ]; then export GMX_CUDA_GRAPH=1; else unset GMX_CUDA_GRAPH; fi
    echo ">>> $(date +%H:%M:%S) setting=$SETTING benchmark=$i variant=$V gpu_id=$GPU_ID"
    telem_start ${TAG}
    T0=$(date +%s.%N)
    gmx mdrun $OPTIONS -s ${INPUTFILE_LOCATION}$i.tpr -deffnm ${TAG}_perflog -g ${TAG}_perflog.log -gpu_id 0 > ${TAG}_perflog.stdout 2>&1 < /dev/null
    RC=$?; T1=$(date +%s.%N)
    telem_stop
    echo "$i,$SETTING,$V,$T0,$T1,$RC,$(hostname -s)" >> $OUTROOT/runlog.csv
    [ $RC -eq 0 ] && touch ${TAG}.done
    rm -f ${TAG}_perflog.{trr,xtc,edr,cpt,gro} ${TAG}_perflog_prev.cpt
    grep -m1 "Performance:" ${TAG}_perflog.log
    sleep 10
done
echo "End: $(date) / $(date +%s)"
