#!/bin/bash -l
#SBATCH --job-name=defStreamA100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=00:30:00
#SBATCH --output=defStreamA100-%j.out
#SBATCH --export=ALL
# Default-clock, default-power-limit BabelStream test run on A100 with telemetry (no sudo needed).
# Usage: sbatch run_stream_default_A100.sh <run-name>

module load cuda 2>/dev/null || true

export CUDA_VISIBLE_DEVICES=0
export GPU_ID=0 VENDOR=nvidia GPU=A100 TDP=400
BABELSTREAM_BIN="${BABELSTREAM_BIN:-$HOME/BabelStream/build-a100/cuda-stream}"
[ -x "$BABELSTREAM_BIN" ] || { echo "ERROR: BabelStream binary not found or not executable: $BABELSTREAM_BIN"; exit 1; }
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh   # submit from the folder with telemetry.sh

mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{
    date
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES GPU_ID=$GPU_ID"
    nvidia-smi -i $GPU_ID -q 2>/dev/null | grep -E "Product Name|Driver Version|CUDA Version|Power Limit"
    $BABELSTREAM_BIN --help 2>&1 | head -2
    echo "NV_QUERY=$NV_QUERY"
} >> $OUTROOT/env.txt

# arrays of 2^29 doubles (4 GiB each, >> last-level cache), 100 iterations; about 10-30 s
STREAM_N=${STREAM_N:-536870912}; STREAM_NTIMES=${STREAM_NTIMES:-100}
SETTING=default
OUTDIR=$OUTROOT/$SETTING; mkdir -p $OUTDIR; cd $OUTDIR
TAG=stream_${SETTING}

trap "telem_stop" EXIT
trap "exit 1" SIGINT SIGTERM

echo ">>> $(date +%H:%M:%S) setting=$SETTING bin=$BABELSTREAM_BIN arraysize=$STREAM_N numtimes=$STREAM_NTIMES gpu_id=$GPU_ID"
telem_start $TAG
T0=$(date +%s.%N)
$BABELSTREAM_BIN --arraysize $STREAM_N --numtimes $STREAM_NTIMES > ${TAG}.out 2>&1 < /dev/null
RC=$?; T1=$(date +%s.%N)
telem_stop

echo "babelstream,$SETTING,base,$T0,$T1,$RC,$(hostname -s)" >> $OUTROOT/runlog.csv
[ $RC -eq 0 ] && touch ${TAG}.done
echo "Exit code: $RC"
grep -E "^(Copy|Mul|Add|Triad|Dot)" ${TAG}.out || tail -n 20 ${TAG}.out
echo "End: $(date) / $(date +%s)"
