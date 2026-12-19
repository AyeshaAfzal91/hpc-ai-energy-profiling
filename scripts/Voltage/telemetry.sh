#!/bin/bash
# Telemetry helpers, sourced by the run_gromacs_*.sh scripts (submit them from this folder).
#   telem_start <prefix>   starts the loggers;  telem_stop   stops them
# Files per run: <prefix>_powerlog.csv (100 ms), _energy.csv (NVML counter, 1 s), _voltlog.csv (NVVDD), _nodelog.csv (IPMI/RAPL, 2 s)
TELEM_MS=${TELEM_MS:-100}
ENABLE_VOLT=${ENABLE_VOLT:-1}            # NVIDIA: NVVDD via nvidia-gpu-sensors
ENABLE_NODE=${ENABLE_NODE:-0}            # 1: node log every NODE_S s (CPU RAPL energy; IPMI via ipmitool or ipmi-sensors if sudo -n allows it)
NVSENSORS_BIN=${NVSENSORS_BIN:-$HOME/GROMACS-BAthesis/gpu-campaign-min/nvidia-gpu-sensors/build/nvidia-gpu-sensors}
[ -x "$NVSENSORS_BIN" ] || NVSENSORS_BIN="${SCRIPT_DIR:-.}/nvidia-gpu-sensors/build/nvidia-gpu-sensors"
NVSENSORS_TEMP_COL=${NVSENSORS_TEMP_COL:-2}; NVSENSORS_VOLT_COL=${NVSENSORS_VOLT_COL:-6}
VENV_PYTHON="$HOME/Markus-BA-Thesis/gpu-campaign-min/testcluster_venv/bin/python"

NV_WANTED="timestamp power.draw utilization.gpu power.draw.instant utilization.memory clocks.sm clocks.mem temperature.gpu temperature.memory voltage.graphics clocks_event_reasons.active clocks_throttle_reasons.active enforced.power.limit pstate fan.speed"
nv_fields() {   # keep only the fields this driver knows
    local help out=""; help=$(nvidia-smi --help-query-gpu 2>/dev/null)
    for f in $NV_WANTED; do
        echo "$help" | grep -q "\"$f\"" || continue
        [ "$f" = clocks_throttle_reasons.active ] && [[ $out == *clocks_event_reasons* ]] && continue
        out="${out:+$out,}$f"
    done; echo "$out"
}
[ "$VENDOR" = nvidia ] && NV_QUERY=$(nv_fields)

node_logger() {   # every NODE_S s: epoch, CPU package energy [uJ] per socket (RAPL), IPMI readings ("name=value unit;...")
    # IPMI is tried in the exact forms that site sudo rules usually allow (arguments must match the rule character by character)
    local rapl; rapl=$(ls /sys/class/powercap/intel-rapl:?/energy_uj /sys/class/powercap/intel-rapl:??/energy_uj 2>/dev/null | tr '\n' ' ')
    local mode=none
    if timeout 10 sudo -n /usr/bin/ipmitool dcmi power reading >/dev/null 2>&1; then mode=ipmitool
    elif timeout 10 sudo -n /usr/sbin/ipmi-sensors --sensor-types=Fan,Power_Supply,Current >/dev/null 2>&1; then mode=freeipmi; fi
    echo "# rapl=[$rapl] ipmi=$mode"
    echo "epoch,rapl_uj,ipmi"
    while true; do
        local t r="" s=""
        t=$(date +%s.%N)
        for f in $rapl; do r="$r$(cat $f 2>/dev/null) "; done
        case $mode in
            ipmitool) s=$(timeout 5 sudo -n /usr/bin/ipmitool dcmi power reading 2>/dev/null | awk -F: '/Instantaneous/ {gsub(/^ +/,"",$2); printf "node_power=%s;", $2}') ;;
            freeipmi) s=$(timeout 5 sudo -n /usr/sbin/ipmi-sensors --sensor-types=Fan,Power_Supply,Current 2>/dev/null | awk -F'|' 'NR>1 {gsub(/^ +| +$/,"",$2); gsub(/^ +| +$/,"",$4); gsub(/^ +| +$/,"",$5); if ($4!="N/A") printf "%s=%s %s;", $2, $4, $5}') ;;
        esac
        echo "$t,${r% },\"$s\""
        sleep ${NODE_S:-2}
    done
}

preflight() {   # fail early instead of hanging on a password prompt
    local ok=1
    if [ "$VENDOR" = nvidia ]; then
        sudo -n /usr/bin/nvidia-smi --reset-gpu-clocks > /dev/null 2>&1 || { echo "PREFLIGHT: 'sudo -n nvidia-smi --reset-gpu-clocks' refused"; ok=0; }
        sudo -n /usr/bin/nvidia-smi --power-limit=$TDP > /dev/null 2>&1 || { echo "PREFLIGHT: 'sudo -n nvidia-smi --power-limit=$TDP' refused"; ok=0; }
        nvidia-smi -q -d PERFORMANCE > /dev/null 2>&1; nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | grep -qi enabled || echo "PREFLIGHT: persistence mode off (locked clocks may be lost between runs)"
        if [ "$ENABLE_VOLT" = 1 ]; then $NVSENSORS_BIN > /dev/null 2>&1 || echo "PREFLIGHT: nvidia-gpu-sensors failed, no voltage log"; fi
    else
        sudo -n -l 2>/dev/null | grep -q 'amd-smi\|rocm-smi' || { echo "PREFLIGHT: no NOPASSWD rule for amd-smi/rocm-smi"; ok=0; }
    fi
    [ $ok = 1 ]
}

TELEM_PIDS=""
_TELEM_PREFIX=""
_TELEM_DIR=""
_TELEM_VOLT_MODE=""   # nvsensors | nvsmi | none

_telem_detect_volt() {
    # Probe voltage source once per job; always print diagnostics to stdout (the Slurm .out file).
    [ -n "$_TELEM_VOLT_MODE" ] && return 0
    if [ "$ENABLE_VOLT" != 1 ]; then
        _TELEM_VOLT_MODE="none"
        return 0
    fi
    if [ -x "$NVSENSORS_BIN" ]; then
        local out err rc errfile
        errfile=$(mktemp)
        out=$("$NVSENSORS_BIN" --query gpu,nvvdd 2>"$errfile"); rc=$?
        err=$(head -n 3 "$errfile" | tr '\n' ' '); rm -f "$errfile"
        if [ $rc -eq 0 ] && [ -n "$out" ]; then
            local sample_v sample_t
            sample_t=$(printf '%s\n' "$out" | awk -v g="$GPU_ID" 'NR==2*g+1{print $1}')
            sample_v=$(printf '%s\n' "$out" | awk -v g="$GPU_ID" 'NR==2*g+2{print $1}')
            if [ -n "$sample_v" ]; then
                _TELEM_VOLT_MODE="nvsensors"
                if [[ ! "$sample_v" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
                    echo "TELEMETRY NOTE: nvidia-gpu-sensors reports temp=${sample_t:-?} nvvdd=${sample_v} at idle (will re-check after run)"
                fi
                return 0
            else
                echo "TELEMETRY WARN: nvidia-gpu-sensors succeeded but returned no entry for GPU_ID=$GPU_ID"
            fi
        else
            echo "TELEMETRY WARN: nvidia-gpu-sensors failed (rc=$rc): ${err:-no stderr output}"
        fi
    else
        echo "TELEMETRY WARN: nvidia-gpu-sensors not found or not executable at $NVSENSORS_BIN"
    fi

    # Optional fallback: native nvidia-smi graphics voltage (if exposed by this driver)
    if [[ "$NV_QUERY" == *voltage.graphics* ]]; then
        local nv_v
        nv_v=$(nvidia-smi -i "$GPU_ID" --query-gpu=voltage.graphics --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')
        if [[ "$nv_v" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
            echo "TELEMETRY WARN: falling back to nvidia-smi voltage.graphics (${nv_v}) for voltlog"
            _TELEM_VOLT_MODE="nvsmi"
            return 0
        fi
    fi

    echo "TELEMETRY WARN: no working voltage source on $(hostname -s 2>/dev/null || echo "${HOSTNAME:-unknown}") (GPU_ID=$GPU_ID); continuing WITHOUT voltage data"
    _TELEM_VOLT_MODE="none"
    return 0
}

telem_start() {
    local p=$1; TELEM_PIDS=""
    _TELEM_PREFIX="$p"
    _TELEM_DIR="$PWD"
    echo "$(date +%s.%N)" > "${p}_t0"          # epoch at start; nvidia-smi timestamps are local time
    if [ "$VENDOR" = nvidia ]; then
        nvidia-smi -i $GPU_ID --loop-ms=$TELEM_MS --query-gpu=$NV_QUERY --format=csv,nounits > "${p}_powerlog.csv" & TELEM_PIDS="$TELEM_PIDS $!"
        local nv_py="$HOME/GROMACS-BAthesis/gpu-campaign-min/venv/bin/python"
        if [ -x "$nv_py" ]; then
            "$nv_py" "$SCRIPT_DIR/nvml_energy.py" $GPU_ID 1.0 > "${p}_energy.csv" 2>/dev/null & TELEM_PIDS="$TELEM_PIDS $!"
        elif [ -z "${_TELEM_ENERGY_WARNED:-}" ]; then
            echo "TELEMETRY WARN: NVML python not found at $nv_py; continuing WITHOUT energy log"
            _TELEM_ENERGY_WARNED=1
        fi
        _telem_detect_volt
        if [ "$_TELEM_VOLT_MODE" = "nvsensors" ]; then
            ( echo "epoch,temp_C,nvvdd_V"; while true; do t=$(date +%s.%N)
                "$NVSENSORS_BIN" --query gpu,nvvdd 2>/dev/null | awk -v g=$GPU_ID -v t=$t 'NR==2*g+1{temp=$1} NR==2*g+2{print t","temp","$1}'
                sleep 0.1; done ) > "${p}_voltlog.csv" & TELEM_PIDS="$TELEM_PIDS $!"
        elif [ "$_TELEM_VOLT_MODE" = "nvsmi" ]; then
            ( echo "epoch,temp_C,nvvdd_V"; while true; do t=$(date +%s.%N)
                nvidia-smi -i $GPU_ID --query-gpu=temperature.gpu,voltage.graphics --format=csv,noheader,nounits 2>/dev/null | awk -F',' -v t=$t '{gsub(/ /,""); printf "%s,%s,%s\n", t, $1, ($2+0 > 10 ? $2/1000.0 : $2)}'
                sleep 0.1; done ) > "${p}_voltlog.csv" & TELEM_PIDS="$TELEM_PIDS $!"
        fi
    else
        if "$VENV_PYTHON" -c "import amdsmi" 2>/dev/null; then
            "$VENV_PYTHON" "$SCRIPT_DIR/amd_telemetry.py" "$GPU_ID" "$TELEM_MS" > "${p}_powerlog.csv" &
            TELEM_PIDS="$TELEM_PIDS $!"
        else
            amd-smi metric -g "$GPU_ID" -p -c -t -w 1 --csv > "${p}_powerlog.csv" &
            TELEM_PIDS="$TELEM_PIDS $!"
        fi
    fi
    [ "$ENABLE_NODE" = 1 ] && { node_logger > "${p}_nodelog.csv" & TELEM_PIDS="$TELEM_PIDS $!"; }
    sleep 1
}

telem_stop() {
    [ -z "$TELEM_PIDS" ] && return 0
    sleep 1
    for pid in $TELEM_PIDS; do kill $pid 2>/dev/null; done
    wait $TELEM_PIDS 2>/dev/null || true
    TELEM_PIDS=""

    # Verify telemetry outputs and warn into the Slurm .out file (never abort the job)
    local base="${_TELEM_DIR}/${_TELEM_PREFIX}"
    local tag="${_TELEM_PREFIX}"
    local np=0 ne=0 nv=0 nv_ok=0 bad_sample=""
    [ -f "${base}_powerlog.csv" ] && np=$(awk 'NR>1{c++} END{print c+0}' "${base}_powerlog.csv")
    [ $np -eq 0 ] && echo "TELEMETRY WARN [$tag]: powerlog.csv has 0 samples"
    if [ "$VENDOR" = nvidia ]; then
        if [ -f "${base}_energy.csv" ]; then
            ne=$(awk 'NR>1{c++} END{print c+0}' "${base}_energy.csv")
            [ $ne -eq 0 ] && echo "TELEMETRY WARN [$tag]: energy.csv has 0 samples"
        fi
        if [ "$ENABLE_VOLT" = 1 ]; then
            if [ -f "${base}_voltlog.csv" ]; then
                read -r nv nv_ok bad_sample <<< "$(awk -F',' 'NR>1{c++; if ($3 ~ /^[0-9]+(\.[0-9]+)?$/) ok++; else if (bad=="") bad=$3} END{print c+0, ok+0, (bad=="" ? "-" : bad)}' "${base}_voltlog.csv")"
                if [ "$nv" -eq 0 ]; then
                    echo "TELEMETRY WARN [$tag]: voltlog.csv has 0 samples (header only)"
                elif [ "$nv_ok" -eq 0 ]; then
                    echo "TELEMETRY WARN [$tag]: voltlog.csv has $nv rows but 0 valid numeric voltages (first value: '$bad_sample')"
                elif [ "$nv_ok" -lt "$nv" ]; then
                    echo "TELEMETRY OK [$tag]: power=$np energy=$ne volt=$nv_ok/$nv valid numeric (mode=$_TELEM_VOLT_MODE)"
                else
                    echo "TELEMETRY OK [$tag]: power=$np energy=$ne volt=$nv valid (mode=$_TELEM_VOLT_MODE)"
                fi
            else
                echo "TELEMETRY WARN [$tag]: no voltlog.csv created (mode=${_TELEM_VOLT_MODE:-none})"
            fi
        fi
    fi
    return 0
}
