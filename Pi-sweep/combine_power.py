import pandas as pd
import matplotlib.pyplot as plt
import os

benchmarks = ["Pi_cuda"]
architectures = ["icx32-L4", "genoa2-L40"]  # Extend as needed

# Color scheme
colors = {
    'A40': 'blue',
    'A100': 'green',
    'icx32': 'red',
    'genoa2-L40S': 'orange',
}

def plot_all_archs_for_benchmark(benchmark):
    plt.figure(figsize=(10, 6))
    plotted = False

    for arch in architectures:
        csv_file = f"{arch}_output_{benchmark}.csv"
        if not os.path.exists(csv_file):
            print(f"⚠️ Missing CSV: {csv_file}, skipping.")
            continue

        df = pd.read_csv(csv_file)

        # Check required columns
        if 'freq1' not in df.columns or 'freq2' not in df.columns or 'avg_power' not in df.columns:
            print(f"⚠️ CSV {csv_file} missing required columns, skipping.")
            continue

        # Convert columns to numeric
        df['freq1'] = pd.to_numeric(df['freq1'], errors='coerce')
        df['freq2'] = pd.to_numeric(df['freq2'], errors='coerce')
        df['avg_power'] = pd.to_numeric(df['avg_power'], errors='coerce')
        df = df.dropna(subset=['freq1', 'freq2', 'avg_power'])

        if df.empty:
            print(f"⚠️ No valid data in {csv_file}, skipping.")
            continue

        # Plot grouped by freq1 (memory freq)
        for freq1_val in sorted(df['freq1'].unique()):
            subset = df[df['freq1'] == freq1_val]
            plt.plot(
                subset['freq2'].values,
                subset['avg_power'].values,
                marker='o',
                linestyle='-',
                label=f'{arch}, Mem freq = {freq1_val} MHz',
                color=colors.get(arch, None)
            )
            plotted = True

    plt.xlabel('Graphics Frequency [MHz]')
    plt.ylabel('Average Power Consumption [W]')
    plt.title(f'Power vs. Graphics Frequency\nBenchmark: {benchmark}')
    plt.grid(True)
    plt.tight_layout()
    
    if plotted:
        plt.legend()
        plot_filename = f"combined2_power_vs_freq_{benchmark}.png"
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        print(f"✅ Plot saved: {plot_filename}")
    else:
        print(f"⚠️ No data plotted for {benchmark}")

def main():
    for benchmark in benchmarks:
        print(f"\n📊 Creating combined power plot for: {benchmark}")
        plot_all_archs_for_benchmark(benchmark)
    print("\n🎉 All plots completed.")

if __name__ == "__main__":
    main()

