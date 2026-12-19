import pandas as pd
import matplotlib.pyplot as plt
import os

benchmarks = ["Pi_cuda"]
architectures = ["icx32-L4", "genoa2-L40"]

def plot_all_archs_for_benchmark(benchmark):
    plt.figure(figsize=(10, 6))
    colors = {'A40': 'blue', 'A100': 'green', 'icx32': 'red'}

    for arch in architectures:
        csv_file = f"{arch}_perf_{benchmark}.csv"
        if not os.path.exists(csv_file):
            print(f"⚠️ Missing CSV for {arch} - {benchmark}, skipping.")
            continue

        df = pd.read_csv(csv_file)
        df['freq1'] = pd.to_numeric(df['freq1'], errors='coerce')
        df['freq2'] = pd.to_numeric(df['freq2'], errors='coerce')
        df['avg_perf'] = pd.to_numeric(df['avg_perf'], errors='coerce')
        df = df.dropna(subset=['freq1', 'freq2', 'avg_perf'])

#        df = df[df['freq1'] == 7251]

        for freq1_val in sorted(df['freq1'].unique()):
            subset = df[df['freq1'] == freq1_val]
            plt.plot(
                subset['freq2'].values,
                subset['avg_perf'].values,
                marker='o',
                linestyle='-',
                label=f'{arch}, Mem freq = {freq1_val} MHz',
                color=colors.get(arch, None)
            )

    plt.xlabel('Graphics frequency [MHz]')
    plt.ylabel('Average Performance')
    plt.title(f'Performance vs. Graphics Frequency\nBenchmark: {benchmark}')
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plot_filename = f"combined2_perf_vs_freq_{benchmark}.png"
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"✅ Plot saved: {plot_filename}")

def main():
    for benchmark in benchmarks:
        print(f"📊 Creating combined plot for: {benchmark}")
        plot_all_archs_for_benchmark(benchmark)

    print("🎉 All plots completed.")

if __name__ == "__main__":
    main()

