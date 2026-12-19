#!/bin/bash -l
#SBATCH --job-name=defStreamMI300X
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi300x:1   # ADJUST to your MI300X node
#SBATCH --time=00:30:00
#SBATCH --output=defStreamMI300X-%j.out
#SBATCH --export=ALL
# Default-clock, default-power-limit BabelStream test run on MI300X with telemetry (no sudo needed).
# Usage: sbatch run_stream_default_MI300X.sh <run-name>

export VENDOR=amd GPU=MI300X TDP=750

# Respect Slurm's GPU assignment; resolve the amd-smi / amdsmi index for telemetry
_ngpu=$(amd-smi list 2>/dev/null | grep -c '^[[:space:]]*GPU:')
if [ "${_ngpu:-0}" -le 1 ]; then
    export GPU_ID=0
else
    _dev="${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-0}}}}"
    export GPU_ID="${_dev%%,*}"
fi
[ -z "$ROCR_VISIBLE_DEVICES" ] && [ -z "$HIP_VISIBLE_DEVICES" ] && export ROCR_VISIBLE_DEVICES=$GPU_ID HIP_VISIBLE_DEVICES=$GPU_ID

BABELSTREAM_BIN="${BABELSTREAM_BIN:-$HOME/BabelStream/build-mi300x/hip-stream}"
[ -x "$BABELSTREAM_BIN" ] || { echo "ERROR: BabelStream binary not found or not executable: $BABELSTREAM_BIN"; exit 1; }
[ -z "$1" ] && { echo "usage: sbatch $0 <run-name>"; exit 1; }
OUTROOT=$HOME/GROMACS-BAthesis/runs/$1
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}; source $SCRIPT_DIR/telemetry.sh   # submit from the folder with telemetry.sh

mkdir -p $OUTROOT; [ -f $OUTROOT/runlog.csv ] || echo "bench,setting,variant,t_start,t_end,rc,host" > $OUTROOT/runlog.csv
{
    date
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset} GPU_ID=$GPU_ID"
    amd-smi version 2>/dev/null
    amd-smi static -g $GPU_ID 2>/dev/null | grep -E "MARKET_NAME|POWER_CAP|MAX_POWER"
    $BABELSTREAM_BIN --help 2>&1 | head -2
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
