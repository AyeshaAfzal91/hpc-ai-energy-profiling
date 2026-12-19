#!/bin/bash -l
module load python
pip install -r requirements.txt
python3 plot_power_powercap.py 
python3 plot_power.py
python3 plot_perf_powercap.py
python3 plot_perf.py
python3 combine_power_powercap_plot.py
python3 combine_power.py
python3 combine_perf_powercap_plot.py
python3 combine_plot.py
