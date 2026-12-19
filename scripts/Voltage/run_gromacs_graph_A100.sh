#!/bin/bash -l
#SBATCH --job-name=graphA100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH -C el8
#SBATCH --reservation=powercapped-ihpc161h-a100
#SBATCH --time=06:00:00
#SBATCH --output=graphA100-%j.out
#SBATCH --export=ALL
# GPU graphs off/on for 2md_start0 (smallest system, most host-bound) at every clock of the freq sweep, interleaved. Usage: sbatch run_gromacs_graph_A100.sh <run-name>

# === Load modules ===
module load gromacs/2024.4-gcc11.2.0-mkl-cuda # for alex

# === GROMACS GPU environment settings ===
export GMX_GPU_PME_DECOMPOSITION=1
export GMX_USE_GPU_BUFFER_OPS=1
export GMX_DISABLE_GPU_TIMING=1
export GMX_ENABLE_DIRECT_GPU_COMM=1
export CUDA_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=nvidia GPU=A100 TDP=400
# Fixed 5-min runs; -resethway: GROMACS times only the second half (no setup/PME tuning), the power window is matched to it
export MAXH=0.083
export OPTIONS="-nsteps -1 -maxh $MAXH -resethway -noconfout -ntomp 16 -bonded gpu -update gpu -pme gpu -nb gpu -ntmpi 1 -pin on -pinstride 1"
export INPUTFILE_LOCATION="$HOME/GROMACS-BAthesis/inputs/"
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh   # submit from the folder with telemetry.sh
preflight || exit 1
mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{ date; nvidia-smi -q 2>/dev/null | grep -E "Driver Version|CUDA Version"; amd-smi version 2>/dev/null; gmx --version 2>/dev/null | grep -E "GROMACS version|GPU support"; echo "OPTIONS=$OPTIONS"; echo "NV_QUERY=$NV_QUERY"; } >> $OUTROOT/env.txt

SETTINGS=(210 300 390 480 570 660 750 840 900 930 960 990 1020 1050 1080 1140 1200 1275 1350 1410)
BENCHMARKS=(2md_start0)
VARIANTS=(graph0 graph1)      # graph0 = GMX_CUDA_GRAPH unset, graph1 = GMX_CUDA_GRAPH=1

# === one run per (setting, benchmark, graphs off/on) in randomized order (fixed seed, reproducible); finished runs are skipped on restart ===
mapfile -t RUNS < <(for J in "${SETTINGS[@]}"; do for i in "${BENCHMARKS[@]}"; do for V in "${VARIANTS[@]}"; do echo "$J $i $V"; done; done; done | shuf --random-source=<(yes 20261210))
trap "telem_stop; sudo -n /usr/bin/nvidia-smi --reset-gpu-clocks > /dev/null; sudo -n /usr/bin/nvidia-smi --power-limit=400 > /dev/null" EXIT
trap "exit 1" SIGINT SIGTERM
sudo -n /usr/bin/nvidia-smi --power-limit=400 > /dev/null
for run in "${RUNS[@]}"; do
    read J i V <<< "$run"
    OUTDIR=$OUTROOT/$V/$J; mkdir -p $OUTDIR; cd $OUTDIR
    TAG=${i}_${V}_${J}
    [ -f ${TAG}.done ] && continue
    [ -f "${INPUTFILE_LOCATION}$i.tpr" ] || { echo "ERROR: ${INPUTFILE_LOCATION}$i.tpr not found! Skipping $i."; continue; }
    sudo -n /usr/bin/nvidia-smi --lock-gpu-clocks="$J,$J" > /dev/null || { echo "clock lock refused (sudo rule?)"; exit 1; }
    if [ "$V" = graph1 ]; then export GMX_CUDA_GRAPH=1; else unset GMX_CUDA_GRAPH; fi
    echo ">>> $(date +%H:%M:%S) clock=$J benchmark=$i variant=$V"
    telem_start ${TAG}
    T0=$(date +%s.%N)
    gmx mdrun $OPTIONS -s ${INPUTFILE_LOCATION}$i.tpr -deffnm ${TAG}_perflog -g ${TAG}_perflog.log -gpu_id 0 > ${TAG}_perflog.stdout 2>&1 < /dev/null
    RC=$?; T1=$(date +%s.%N)
    telem_stop
    echo "$i,$J,$V,$T0,$T1,$RC,$(hostname -s)" >> $OUTROOT/runlog.csv
    [ $RC -eq 0 ] && touch ${TAG}.done
    rm -f ${TAG}_perflog.{trr,xtc,edr,cpt,gro} ${TAG}_perflog_prev.cpt
    grep -m1 "Performance:" ${TAG}_perflog.log
    sleep 10
done
echo "End: $(date) / $(date +%s)"
