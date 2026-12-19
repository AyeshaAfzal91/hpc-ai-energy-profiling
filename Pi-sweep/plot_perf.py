import pandas as pd
import matplotlib.pyplot as plt
import re
import glob
import csv
import os

benchmarks = ["Pi_cuda"]  # "2md_start0", "FL_md1_berendsen", "PI_large_test", "eag1", "rnanvt", "stmv_pme_nvt"
architectures = ["icx32-L4", "genoa2-L40"]  # "gracehop1", "icx32", "genoa2-0", "genoa2-1"

def extract_perf_data(arch, benchmark):
    perf_dict = {}
    count_dict = {}

    pattern_freq = re.compile(r'Freq(\d+)-(\d+)')
    pattern_time = re.compile(r'Execution time \(s\):\s*([\d.]+)')

    # Find all *_output.txt files
    files = glob.glob(f"{arch}/*/*_output.txt")

    for filepath in files:
        # Extract freq1, freq2 from the file path
        freq_match = pattern_freq.search(filepath)
        if not freq_match:
            continue
        freq1, freq2 = freq_match.groups()

        # Extract execution time (s) from file content
        with open(filepath, 'r') as f:
            for line in f:
                time_match = pattern_time.search(line)
                if time_match:
                    exec_time = float(time_match.group(1))
                    if exec_time > 0:
                        perf = 1000000000000.0 / exec_time  # Performance = 1 / time in it/s
                        key = (freq1, freq2)
                        perf_dict[key] = perf_dict.get(key, 0) + perf
                        count_dict[key] = count_dict.get(key, 0) + 1
                    break  # No need to process further lines

    # Write averages to CSV with conversion to Git/s
    output_filename = f"{arch}_perf_{benchmark}.csv"
    with open(output_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['freq1', 'freq2', 'avg_perf'])
        for key in sorted(perf_dict.keys(), key=lambda x: (int(x[0]), int(x[1]))):
            avg_perf = perf_dict[key] / count_dict[key]
            avg_perf_git = avg_perf / 1e9  # Convert it/s to Git/s
            writer.writerow([key[0], key[1], avg_perf_git])

    return output_filename

def plot_perf_data(arch, benchmark, csv_file):
    df = pd.read_csv(csv_file)

    # Convert columns to numeric, drop rows with missing data
    df['freq1'] = pd.to_numeric(df['freq1'], errors='coerce')
    df['freq2'] = pd.to_numeric(df['freq2'], errors='coerce')
    df['avg_perf'] = pd.to_numeric(df['avg_perf'], errors='coerce')
    df = df.dropna(subset=['freq1', 'freq2', 'avg_perf'])

    print(f"📊 Loaded data shape for {arch} - {benchmark}: {df.shape}")
    if not df.empty:
        print(df.head())

    plt.figure(figsize=(10, 6))

    for freq1_val in sorted(df['freq1'].unique()):
        subset = df[df['freq1'] == freq1_val]
        plt.plot(
            subset['freq2'].values,
            subset['avg_perf'].values,
            marker='o',
            linestyle='-',
            label=f'Mem freq = {freq1_val} MHz'
        )

    plt.xlabel('Graphics frequency [MHz]')
    plt.ylabel('Average Performance [Git/s]')
    plt.title(f'Performance vs. Graphics frequency\n{arch} - {benchmark}')
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(True)
    if not df.empty:
        plt.legend()
    plt.tight_layout()

    plot_filename = f"{arch}_perf_vs_freq_{benchmark}.png"
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"📈 Plot for {arch} - {benchmark} saved to {plot_filename}")

def main():
    for arch in architectures:
        for benchmark in benchmarks:
            print(f"🔍 Processing {arch} - {benchmark}")
            csv_file = extract_perf_data(arch, benchmark)
            if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
                plot_perf_data(arch, benchmark, csv_file)
            else:
                print(f"⚠️ No data found for {arch} - {benchmark}, skipping plot.")

    print("✅ Performance plotting complete for all architectures and benchmarks.")

if __name__ == "__main__":
    main()

