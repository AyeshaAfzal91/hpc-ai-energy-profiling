#!/bin/bash -l
#SBATCH --job-name=bench-freq-firestarter
#SBATCH --nodes=1
#SBATCH --nodelist=aquavan1
#SBATCH --reservation=power-bench-ihpc161h
#SBATCH --time=24:00:00
#SBATCH --output=freq_%j.out
#SBATCH --error=freq_%j.err

if [ $# -ne 4 ]; then
    echo "Usage: ${0} [result-dir] [freq-start] [freq-end] [freq-step]"
    exit 1
fi

## 1. Try to get the GPUs from AMD's native environment variable first
#if [ -n "$ROCR_VISIBLE_DEVICES" ]; then
#    RAW_GPUS=$ROCR_VISIBLE_DEVICES
#elif [ -n "$HIP_VISIBLE_DEVICES" ]; then
#    RAW_GPUS=$HIP_VISIBLE_DEVICES
#elif [ -n "$SLURM_JOB_GPUS" ]; then
#    RAW_GPUS=$SLURM_JOB_GPUS
#else
#    # Fallback: If SLURM didn't set ANY variables, query amd-smi directly 
#    # to find all available GPU IDs on this node.
#    RAW_GPUS=$(amd-smi static --csv | awk -F',' 'NR>1 {print $1}' | tr '\n' ',' | sed 's/,$//')
#    
#    # If even that fails, default to GPU 0
#    if [ -z "$RAW_GPUS" ]; then
#        RAW_GPUS="0"
#    fi
#fi
#
## 2. Convert commas to spaces so amd-smi monitor can read it (e.g., "0,1" becomes "0 1")
#export MY_GPU="${RAW_GPUS//,/ }"

# 1. We already set this in your script
export MY_GPU="0"

# 2. Hide all other GPUs from any application launched after this line
export ROCR_VISIBLE_DEVICES=$MY_GPU
export HIP_VISIBLE_DEVICES=$MY_GPU

function reset_clocks() {
    echo "Resetting clocks..."
    # AMD equivalent of nvidia-smi -rgc
    sudo amd-smi reset -g $MY_GPU --perf-determinism
    echo "Done!"
}

# Trap termination signals to ensure clocks always reset if the script is killed
trap 'reset_clocks' 15

RESULT_DIR="$(readlink -f "${1}")"
#rm -fr "${RESULT_DIR}"
mkdir -p "${RESULT_DIR}"

FREQ_START="${2}"
FREQ_END="${3}"
FREQ_STEP="${4}"

LOG_FILE="${RESULT_DIR}/firestarter-bench-$(date +%Y%m%d)-$(hostname -s).$$.log"
echo "Saving bench log also to log file ..."
echo "Please be patient ..."
exec > >( tee "${LOG_FILE}" ) 2>&1

# save script for reference :)
echo "### This is ${0}"
cat "${0}"

echo "Start: $(date)  / $(date +%s)"
echo "########################################"

# Point this to the HIP binary you compiled earlier!
BINARY="$HOME/FIRESTARTER/build/src/FIRESTARTER_HIP"

# Load AMD Environment
module purge
module load rocm/default

export ROCR_VISIBLE_DEVICES=0

#for ((FREQ=FREQ_START; FREQ<=FREQ_END; FREQ+=FREQ_STEP)); do
#    if (( FREQ > FREQ_END )); then
#        FREQ=${FREQ_END}
#    fi
#    
#    GPU_GRAPHICS_CLOCK="${FREQ}"
#
#    # === SET GPU CLOCKS ===  
#    echo "SETTING GPU CLOCKS TO GRAPHICS=${GPU_GRAPHICS_CLOCK} MHz"
#    # AMD equivalent of locking clocks for reproducible benchmarking
#    sudo amd-smi set -g $MY_GPU --perf-determinism "${GPU_GRAPHICS_CLOCK}"
#
#    SUB_RESULT_DIR="${RESULT_DIR}/${GPU_GRAPHICS_CLOCK}"
#    mkdir -p "${SUB_RESULT_DIR}"
#
#    AMDSMI_LOG_FILE="${SUB_RESULT_DIR}/${GPU_GRAPHICS_CLOCK}_powerlog.csv"
#    FSLOG_FILE="${SUB_RESULT_DIR}/${GPU_GRAPHICS_CLOCK}_pid-$$.fsout"
#
#    echo "AMD-SMI Log: ${AMDSMI_LOG_FILE}"
#    echo "FIRESTARTER Log: ${FSLOG_FILE}"
#
#    # Start telemetry in the background (0.1s = 100ms)
#    amd-smi monitor -g $MY_GPU -w 1 --csv > "${AMDSMI_LOG_FILE}" & 
#    POWER_PID=$!
#    
#    # Run FIRESTARTER in the foreground for exactly 60 seconds
#    "${BINARY}" -n 1 -l 1 -t 60 --period 1000000 > "${FSLOG_FILE}"
#    
#    # When FIRESTARTER finishes its 60 seconds, kill the telemetry
#    kill "${POWER_PID}"
#
#    echo "End: $(date)  / $(date +%s)"
#done

for ((FREQ=FREQ_START; FREQ<=FREQ_END; FREQ+=FREQ_STEP)); do
    if (( FREQ > FREQ_END )); then
        FREQ=${FREQ_END}
    fi
    
    GPU_GRAPHICS_CLOCK="${FREQ}"

    # === SET GPU CLOCKS ===  
    echo "SETTING GPU CLOCKS TO GRAPHICS=${GPU_GRAPHICS_CLOCK} MHz"
    sudo amd-smi set --perf-determinism "${GPU_GRAPHICS_CLOCK}"

    SUB_RESULT_DIR="${RESULT_DIR}/${GPU_GRAPHICS_CLOCK}"
    mkdir -p "${SUB_RESULT_DIR}"

    AMDSMI_LOG_FILE="${SUB_RESULT_DIR}/${GPU_GRAPHICS_CLOCK}_powerlog.csv"
    FSLOG_FILE="${SUB_RESULT_DIR}/${GPU_GRAPHICS_CLOCK}_pid-$$.fsout"

    echo "AMD-SMI Log: ${AMDSMI_LOG_FILE}"
    echo "FIRESTARTER Log: ${FSLOG_FILE}"
    
    # 1. Write the CSV header ONCE
    echo "Timestamp,GPU0,GPU1,GPU2,GPU3,GPU4,GPU5,GPU6,GPU7" > "${AMDSMI_LOG_FILE}"

    # 2. Run FIRESTARTER for 150 seconds in the background
    "${BINARY}" -g 1 -n 1 -l 1 -t 120 --report --period 1000000 > "${FSLOG_FILE}" &
    FS_PID=$!
    
    # 3. Log the power using rocm-smi every 5 seconds WHILE Firestarter is running
    while kill -0 $FS_PID 2>/dev/null; do
        # Get the current UNIX timestamp
        TS=$(date +%s)
        
        # Grab the Package Power in Watts for all GPUs, extract numbers, and comma-separate them
        POWERS=$(rocm-smi --showpower | grep "Package Power" | awk '{print $NF}' | paste -sd "," -)
        
        # Write to the CSV
        echo "$TS,$POWERS" >> "${AMDSMI_LOG_FILE}"
        
        sleep 1
    done

    # 4. Wait for the background process to cleanly finish
    wait $FS_PID

    echo "End: $(date)  / $(date +%s)"
done
reset_clocks
curl -H "Content-Type: application/json" \
     -d '{"content": " <@411136169829597185> **FIRESTARTER Sweep Complete on aquavan1!**"}' \
     "https://discord.com/api/webhooks/1523975303553093724/m8Sh1dJiPnDjsFj_p4c-YCDHfrtr2Ya3V-Mz-yLjb5DTcFmYq9X1JTh5TWhH5zBZgYis"
