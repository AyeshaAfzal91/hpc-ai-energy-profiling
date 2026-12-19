#!/bin/bash -l

# === Define list of power caps to sweep (in Watts) ===
POWER_LIMIT_LIST=(
  350
  340
  330
  320
  310
  300
  295
  290
  285
  280
  275
  270
  265
  260
  255
  250
  245
  240
  235
  230
  225
  220
  215
  210
  205
  200
  195
  190
  185
  180
  175
  170
  165
  160
  155
  150
  145
  140
  135
  130
  125
  120
  115
  110
  105
  100
)

BENCH_SCRIPT=./run_pi_cuda_powercap_L40.sh # Make sure this script uses $POWER_LIMIT

# === Loop over all power cap values ===
for POWER_LIMIT in "${POWER_LIMIT_LIST[@]}"; do
  export POWER_LIMIT
  echo ">>> Running benchmark at POWER_LIMIT=${POWER_LIMIT}W"
  sbatch --export=POWER_LIMIT $BENCH_SCRIPT
  sleep 5
done

