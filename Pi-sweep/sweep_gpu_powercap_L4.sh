#!/bin/bash -l

# === Define list of power caps to sweep (in Watts) ===
POWER_LIMIT_LIST=(
  40
  41
  42
  43
  44
  45
  46
  47
  48
  49
  50
  51
  52
  53
  54
  55
  56
  57
  58
  59
  60
  61
  62
  63
  64
  65
  66
  67
  68
  69
  70
  71
  72
  73
  74
  75
)


BENCH_SCRIPT=./run_pi_cuda_powercap_L4.sh # Make sure this script uses $POWER_LIMIT

# === Query supported min and max power limits from GPU ===
#read MIN_POWER MAX_POWER <<< $(nvidia-smi -q -d POWER | awk '/Min Power Limit/ {min=$5} /Max Power Limit/ {max=$5} END {print min, max}')

#echo "Supported Power Limit Range: ${MIN_POWER}W – ${MAX_POWER}W"

# === Loop over all power cap values ===
for POWER_LIMIT in "${POWER_LIMIT_LIST[@]}"; do
 # if (( POWER_LIMIT < MIN_POWER || POWER_LIMIT > MAX_POWER )); then
 #   echo ">>> Skipping unsupported power limit: ${POWER_LIMIT}W"
 #   continue
 # fi

  export POWER_LIMIT
  echo ">>> Running benchmark at POWER_LIMIT=${POWER_LIMIT}W"
  sbatch --export=ALL,POWER_LIMIT $BENCH_SCRIPT
  sleep 5
done

