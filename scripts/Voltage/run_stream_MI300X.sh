#!/bin/bash -l
#SBATCH --job-name=streamMI300X
#SBATCH --nodes=1
#SBATCH --nodelist=aquavan1
#####SBATCH --gres=gpu:mi300x:1   # ADJUST to your MI300X node
#SBATCH --time=04:00:00
#SBATCH --output=streamMI300X-%j.out
#SBATCH --export=ALL
# Bandwidth vs. locked SM clock on MI300X for f_B: BabelStream (Copy/Mul/Add/Triad/Dot), 15 MHz steps over the clock range, one run each.
# Usage: sbatch run_stream_MI300X.sh <run-name>


export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=amd GPU=MI300X TDP=750
BABELSTREAM_BIN="${BABELSTREAM_BIN:-$HOME/BabelStream/build-mi300x/hip-stream}"
[ -x "$BABELSTREAM_BIN" ] || { echo "ERROR: BabelStream binary not found or not executable: $BABELSTREAM_BIN"; exit 1; }
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh
preflight || exit 1
mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{ date; nvidia-smi -q 2>/dev/null | grep -E "Driver Version|CUDA Version"; amd-smi version 2>/dev/null; $BABELSTREAM_BIN --help 2>&1 | head -2; echo "NV_QUERY=$NV_QUERY"; } >> $OUTROOT/env.txt
# === MI300X clock/cap control: REPLACE the bodies with the exact commands of your existing MI300X sweep (need sudo rules) ===
amd_set_clock()   { sudo -n /usr/bin/amd-smi set -g $GPU_ID --perf-determinism "$1" > /dev/null; }
amd_reset_clock() { sudo -n /usr/bin/amd-smi reset -g $GPU_ID --perf-determinism > /dev/null 2>&1; }
amd_set_cap()     { sudo -n /usr/bin/amd-smi set -g $GPU_ID --power-cap "$1" > /dev/null; }   # check units of your amd-smi version
amd_reset_cap()   { sudo -n /usr/bin/amd-smi set -g $GPU_ID --power-cap 750 > /dev/null; }

# arrays of 2^29 doubles (4 GiB each, >> last-level cache), 100 iterations; about 10-30 s per clock
STREAM_N=${STREAM_N:-536870912}; STREAM_NTIMES=${STREAM_NTIMES:-100}
mapfile -t RUNS < <(seq 500 15 2100 | shuf --random-source=<(yes 20261210))
trap "telem_stop; amd_reset_clock" EXIT
trap "exit 1" SIGINT SIGTERM
for J in "${RUNS[@]}"; do
    OUTDIR=$OUTROOT/$J; mkdir -p $OUTDIR; cd $OUTDIR; TAG=stream_$J
    [ -f ${TAG}.done ] && continue
    amd_set_clock $J || { echo "clock command refused"; exit 1; }
    telem_start $TAG; T0=$(date +%s.%N)
    $BABELSTREAM_BIN --arraysize $STREAM_N --numtimes $STREAM_NTIMES > ${TAG}.out 2>&1 < /dev/null; RC=$?
    T1=$(date +%s.%N); telem_stop
    echo "babelstream,$J,base,$T0,$T1,$RC,$(hostname -s)" >> $OUTROOT/runlog.csv
    [ $RC -eq 0 ] && touch ${TAG}.done
    echo "$J MHz: $(grep -m1 '^Triad' ${TAG}.out)"
    sleep 3
done
echo "End: $(date) / $(date +%s)"
