import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re

# ==========================================
# Configuration
# ==========================================
base_dir = "./results28"  # Change to your frequency or powercap directory

x_values = []
power_values = []
gflops_values = []
efficiency_values = []

# Find all CSV files
csv_files = glob.glob(f"{base_dir}/*/*_powerlog.csv")

for csv_file in csv_files:
    dir_name = os.path.dirname(csv_file)
    filename = os.path.basename(csv_file)
    
    try:
        # Extract the X-axis value (Power Cap or Frequency) from the folder/filename
        x_val = int(filename.split('_')[0])
    except ValueError:
        continue 
    
    # --- 1. EXTRACT POWER (With Dynamic 85% Filtering) ---
    df = pd.read_csv(csv_file)
    if len(df) == 0:
        continue

    # Auto-detect active GPU
    gpu_cols = [col for col in df.columns if col.startswith('GPU')]
    if not gpu_cols:
        continue
        
    target_gpu = df[gpu_cols].max().idxmax()
    
    max_power = df[target_gpu].max()
    threshold = max_power * 0.85
    stabilized_df = df[df[target_gpu] >= threshold]
    
    if len(stabilized_df) > 0:
        avg_power = stabilized_df[target_gpu].mean()
    else:
        avg_power = df[target_gpu].mean()

    # --- 2. EXTRACT PERFORMANCE ---
    fsout_files = glob.glob(os.path.join(dir_name, f"{x_val}_*.fsout")) + glob.glob(os.path.join(dir_name, f"{x_val}_*.log"))
    if not fsout_files:
        continue
    
    fsout_file = fsout_files[0]
    
    with open(fsout_file, 'r') as f:
        content = f.read()
        
    # Match the new patched output format
    match = re.search(r'DGFLOPS=([\d\.]+)', content)
    if not match:
        continue
        
    gflops = float(match.group(1))
    
    # --- 3. CALCULATE EFFICIENCY ---
    efficiency = gflops / avg_power 
    
    # Append EVERYTHING needed for both plots
    x_values.append(x_val)
    power_values.append(avg_power)
    gflops_values.append(gflops)
    efficiency_values.append(efficiency)

# Create a DataFrame and sort by the raw parameter (Cap/Freq) 
data = pd.DataFrame({
    'Parameter': x_values,
    'Power': power_values,
    'GFLOPS': gflops_values,
    'Efficiency': efficiency_values
})
data = data.sort_values(by='Parameter')

if not data.empty:
    # ==========================================
    # Plot 1: Power Draw vs. Set Parameter
    # ==========================================j
    fig1, ax1 = plt.subplots(figsize=(9, 6))
    
    ax1.plot(data['Parameter'], data['Power'], marker='o', color='darkred', linewidth=2, markersize=8)
    
    ax1.set_xlabel('Graphics frequency [MHz])', fontsize=12)
    ax1.set_ylabel('Average GPU Power draw [W]', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(ymin=0)
    plt.xlim(xmin=0)

    fig1.tight_layout()
    fig1.savefig('frequency_900.png', format='png', dpi=300)
    print("Saved power draw plot to frequency_900.png")

    # ==========================================
    # Plot 2: The Pareto Sweetspot Curve
    # ==========================================
    fig2, ax_p = plt.subplots(figsize=(9, 6))
    
    # Plot the line tracing the parameter scaling
    ax_p.plot(data['GFLOPS'], data['Efficiency'], marker='o', linestyle='-', color='#007acc', linewidth=1.5, markersize=5, label='MI300X Curve')

    # --- AUTOMATIC ANNOTATION ---
    # Find the row with the absolute highest efficiency
    best_idx = data['Efficiency'].idxmax()
    best_gflops = data.loc[best_idx, 'GFLOPS']
    best_eff = data.loc[best_idx, 'Efficiency']
    best_param = data.loc[best_idx, 'Parameter']

    # Draw an arrow pointing to the sweet spot
    ax_p.annotate(f'{best_param} MHz', 
                 xy=(best_gflops, best_eff), 
                 xytext=(best_gflops - (data['GFLOPS'].max() * 0.1), best_eff + (data['Efficiency'].max() * 0.05)),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                 fontsize=11, fontweight='bold')

    # Formatting
    #ax_p.set_title('MI300X Energy Sweetspot under FIRESTARTER Load', fontsize=14, fontweight='bold')
    plt.ylim(ymin=0)
    plt.xlim(xmin=0)
    ax_p.set_xlabel('Performance [GFLOPS]', fontsize=12)
    ax_p.set_ylabel('Efficiency [GFLOPS / W]', fontsize=12)
    ax_p.grid(True, linestyle='-', alpha=0.3)
    ax_p.legend(loc='lower left')

    fig2.tight_layout()
    fig2.savefig('performance_efficiency_frequency.png', format='png', dpi=300)
    print("Saved Pareto sweetspot plot to performance_efficiency_frequency.png")

else:
    print("No valid data points found. Double check your base_dir.")
