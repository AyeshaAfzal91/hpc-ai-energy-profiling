#!/bin/bash -l
#SBATCH --job-name=freqMI300X
#SBATCH --nodes=1
#SBATCH --nodelist=aquavan1
####SBATCH --gres=gpu:mi300x:1   # ADJUST to your MI300X node
#SBATCH --nodelist=aquavan1
#SBATCH --time=15:00:00
#SBATCH --output=freqMI300X-%j.out
#SBATCH --export=ALL
# Locked-clock sweep on MI300X: 19 clocks x 6 benchmarks, one run each, full telemetry. Usage: sbatch run_gromacs_freq_MI300X.sh <run-name>

# === Load modules ===
export PATH=$HOME/gromacs_hip/bin:$PATH   # HIP build of the existing MI300X sweep

# === GROMACS GPU environment settings ===
export GMX_GPU_PME_DECOMPOSITION=1
export GMX_USE_GPU_BUFFER_OPS=1
export GMX_DISABLE_GPU_TIMING=1
export GMX_ENABLE_DIRECT_GPU_COMM=1
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=amd GPU=MI300X TDP=750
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

# === MI300X clock/cap control: REPLACE the bodies with the exact commands of your existing MI300X sweep (need sudo rules) ===
amd_set_clock()   { sudo -n /usr/bin/amd-smi set -g $GPU_ID --perf-determinism "$1" > /dev/null; }
amd_reset_clock() { sudo -n /usr/bin/amd-smi reset -g $GPU_ID --perf-determinism > /dev/null 2>&1; }
amd_set_cap()     { sudo -n /usr/bin/amd-smi set -g $GPU_ID --power-cap "$1" > /dev/null; }   # check units of your amd-smi version
amd_reset_cap()   { sudo -n /usr/bin/amd-smi set -g $GPU_ID --power-cap 750 > /dev/null; }

SETTINGS=(500 600 700 800 900 1000 1100 1150 1200 1250 1300 1400 1500 1600 1700 1800 1900 2000 2100)
BENCHMARKS=(2md_start0 FL_md1_berendsen PI_large_test eag1 rnanvt stmv_pme_nvt)
VARIANTS=(graph0)

# === one run per (setting, benchmark) in randomized order (fixed seed, reproducible); finished runs are skipped on restart ===
mapfile -t RUNS < <(for J in "${SETTINGS[@]}"; do for i in "${BENCHMARKS[@]}"; do for V in "${VARIANTS[@]}"; do echo "$J $i $V"; done; done; done | shuf --random-source=<(yes 20261210))
trap "telem_stop; amd_reset_clock; amd_reset_cap" EXIT
trap "exit 1" SIGINT SIGTERM
amd_reset_cap   # no cap during the clock sweep
for run in "${RUNS[@]}"; do
    read J i V <<< "$run"
    OUTDIR=$OUTROOT/$J; mkdir -p $OUTDIR; cd $OUTDIR
    TAG=${i}_freq_${J}MHz
    [ -f ${TAG}.done ] && continue
    [ -f "${INPUTFILE_LOCATION}$i.tpr" ] || { echo "ERROR: ${INPUTFILE_LOCATION}$i.tpr not found! Skipping $i."; continue; }
    amd_set_clock $J || { echo "clock command refused"; exit 1; }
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
