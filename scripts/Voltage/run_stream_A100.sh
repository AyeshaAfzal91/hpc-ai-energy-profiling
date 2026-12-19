#!/bin/bash -l
#SBATCH --job-name=streamA100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH -C el8
#SBATCH --reservation=powercapped-ihpc161h-a100
#SBATCH --time=04:00:00
#SBATCH --output=streamA100-%j.out
#SBATCH --export=ALL
# Bandwidth vs. locked SM clock on A100 for f_B: BabelStream (Copy/Mul/Add/Triad/Dot), 15 MHz steps over the clock range, one run each.
# Usage: sbatch run_stream_A100.sh <run-name>


export CUDA_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=nvidia GPU=A100 TDP=400
BABELSTREAM_BIN="${BABELSTREAM_BIN:-$HOME/BabelStream/build-a100/cuda-stream}"
[ -x "$BABELSTREAM_BIN" ] || { echo "ERROR: BabelStream binary not found or not executable: $BABELSTREAM_BIN"; exit 1; }
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh
preflight || exit 1
mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{ date; nvidia-smi -q 2>/dev/null | grep -E "Driver Version|CUDA Version"; amd-smi version 2>/dev/null; $BABELSTREAM_BIN --help 2>&1 | head -2; echo "NV_QUERY=$NV_QUERY"; } >> $OUTROOT/env.txt

# arrays of 2^29 doubles (4 GiB each, >> last-level cache), 100 iterations; about 10-30 s per clock
STREAM_N=${STREAM_N:-536870912}; STREAM_NTIMES=${STREAM_NTIMES:-100}
mapfile -t RUNS < <(seq 210 15 1410 | shuf --random-source=<(yes 20261210))
trap "telem_stop; sudo -n /usr/bin/nvidia-smi --reset-gpu-clocks > /dev/null" EXIT
trap "exit 1" SIGINT SIGTERM
for J in "${RUNS[@]}"; do
    OUTDIR=$OUTROOT/$J; mkdir -p $OUTDIR; cd $OUTDIR; TAG=stream_$J
    [ -f ${TAG}.done ] && continue
    sudo -n /usr/bin/nvidia-smi --lock-gpu-clocks="$J,$J" > /dev/null || { echo "clock lock refused (sudo rule?)"; exit 1; }
    telem_start $TAG; T0=$(date +%s.%N)
    $BABELSTREAM_BIN --arraysize $STREAM_N --numtimes $STREAM_NTIMES > ${TAG}.out 2>&1 < /dev/null; RC=$?
    T1=$(date +%s.%N); telem_stop
    echo "babelstream,$J,base,$T0,$T1,$RC,$(hostname -s)" >> $OUTROOT/runlog.csv
    [ $RC -eq 0 ] && touch ${TAG}.done
    echo "$J MHz: $(grep -m1 '^Triad' ${TAG}.out)"
    sleep 3
done
echo "End: $(date) / $(date +%s)"
