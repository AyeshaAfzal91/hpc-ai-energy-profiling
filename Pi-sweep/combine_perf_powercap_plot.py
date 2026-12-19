import pandas as pd
import matplotlib.pyplot as plt
import os

benchmarks = ["Pi_cuda"]
architectures = ["icx32-L4PowerCap", "genoa2-L40PowerCap"] #"genoa2-L40SPowerCap", "icx32-L4PowerCap"]

# Colors for plotting
colors = {
    'A40PowerCap': 'blue',
    'A100PowerCap': 'green',
    'genoa2-L40PowerCap': 'orange',
    'icx32-L4PowerCap': 'red',
}

# Power capping limits (based on your LaTeX table)
powercap_ranges = {
    'A40PowerCap': (100, 300),
    'A100PowerCap': (100, 400),
    'genoa2-L40PowerCap': (100, 300),     # L40
    'icx32-L4PowerCap': (40, 72),         # L4
}

def plot_all_archs_for_benchmark(benchmark):
    plt.figure(figsize=(10, 6))
    plotted_any = False

    for arch in architectures:
        csv_file = f"{arch}_perf_powercap_{benchmark}.csv"
        if not os.path.exists(csv_file):
            print(f"⚠️ Missing CSV for {arch} - {benchmark}, skipping.")
            continue

        df = pd.read_csv(csv_file)

        if 'powercap' not in df.columns or 'avg_perf' not in df.columns:
            print(f"⚠️ CSV {csv_file} missing 'powercap' and/or 'avg_perf', skipping.")
            continue

        df['powercap'] = pd.to_numeric(df['powercap'], errors='coerce')
        df['avg_perf'] = pd.to_numeric(df['avg_perf'], errors='coerce')
        df = df.dropna(subset=['powercap', 'avg_perf'])

        if arch in powercap_ranges:
            min_cap, max_cap = powercap_ranges[arch]
            df = df[(df['powercap'] >= min_cap) & (df['powercap'] <= max_cap)]
        else:
            print(f"⚠️ No power cap range defined for {arch}, skipping.")
            continue

        if df.empty:
            print(f"⚠️ No valid data in range for {arch} - {benchmark}, skipping.")
            continue

        df = df.sort_values(by='powercap')

        plt.plot(
            df['powercap'].values,
            df['avg_perf'].values,
            marker='o',
            linestyle='-',
            label=arch,
            color=colors.get(arch, None)
        )

        plotted_any = True

    plt.xlabel('Power Cap [W]')
    plt.ylabel('Average Performance')
    plt.title(f'Performance vs. Power Cap\nBenchmark: {benchmark}')
    plt.grid(True)
    plt.tight_layout()

    if plotted_any:
        plt.legend()
        plot_filename = f"combined2_perf_vs_powercap_{benchmark}.png"
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        print(f"✅ Plot saved: {plot_filename}")
    else:
        print(f"⚠️ No valid data to plot for benchmark: {benchmark}, plot skipped.")

def main():
    for benchmark in benchmarks:
        print(f"\n📊 Creating combined performance plot for: {benchmark}")
        plot_all_archs_for_benchmark(benchmark)
    print("\n🎉 All performance plots completed.")

if __name__ == "__main__":
    main()

