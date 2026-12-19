#!/usr/bin/env python3
"""MI300X telemetry every PERIOD ms through the amdsmi Python library: epoch plus every numeric field of
gpu_metrics (power, clocks, temperatures, activity, energy accumulator, and voltage_gfx/soc/mem where the
firmware reports them), plus power info and the energy counter. List fields (per-XCD clocks) are averaged.
The header is fixed by the first sample. Usage: amd_telemetry.py GPU_INDEX PERIOD_MS"""
import sys, time, csv
import amdsmi as A
A.amdsmi_init(); h = A.amdsmi_get_processor_handles()[int(sys.argv[1])]
period = float(sys.argv[2])/1000. if len(sys.argv) > 2 else 0.1


def num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool): return v
    if isinstance(v, dict) and 'value' in v: return num(v['value'])
    if isinstance(v, (list, tuple)):
        x = [num(y) for y in v]; x = [y for y in x if y is not None and y < 0xFFFF]
        return sum(x)/len(x) if x else None
    try: return float(v)
    except Exception: return None


def sample():
    row = {'epoch': round(time.time(), 3)}
    for name, fn in (('m', A.amdsmi_get_gpu_metrics_info), ('p', A.amdsmi_get_power_info), ('e', A.amdsmi_get_energy_count)):
        try:
            for k, v in fn(h).items():
                x = num(v)
                if x is not None: row[f'{name}_{k}'] = x
        except Exception:
            pass
    return row


r = sample(); w = csv.DictWriter(sys.stdout, fieldnames=list(r), extrasaction='ignore'); w.writeheader(); w.writerow(r); sys.stdout.flush()
while True:
    time.sleep(period); w.writerow(sample()); sys.stdout.flush()
