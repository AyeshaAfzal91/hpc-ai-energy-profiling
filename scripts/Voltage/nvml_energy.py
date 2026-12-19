#!/usr/bin/env python3
"""Cumulative board energy (mJ) from NVML every PERIOD s: epoch,energy_mJ. Needs nvidia-ml-py (pip install --user nvidia-ml-py).
Gives energy without the partial sampling of power.draw; exits quietly if NVML or the counter is unavailable."""
import sys, time
try:
    import pynvml
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(int(sys.argv[1])); pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
except Exception as e:
    sys.stderr.write(f'nvml energy unavailable: {e}\n'); sys.exit(0)
period = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
print('epoch,energy_mJ', flush=True)
while True:
    print(f'{time.time():.3f},{pynvml.nvmlDeviceGetTotalEnergyConsumption(h)}', flush=True); time.sleep(period)
