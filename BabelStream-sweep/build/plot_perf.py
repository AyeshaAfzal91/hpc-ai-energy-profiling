import pandas as pd
import matplotlib.pyplot as plt
import re
import glob
import csv
import os

benchmarks = ["STREAM"]
architectures = [ "icx32-L4", "genoa2-L40"]

def extract_perf_data(arch, benchmark):
    perf_dict = {}
    count_dict = {}

    pattern_freq = re.compile(r'Freq(\d+)-(\d+)')

    files = glob.glob(f"{arch}/*/*_output.csv")

    for filepath in files:
        freq_match = pattern_freq.search(filepath)
        if not freq_match:
            continue
        freq1, freq2 = freq_match.groups()

        try:
            # 🔍 Read the file to detect header line dynamically
            with open(filepath, 'r') as f:
                lines = f.readlines()

            # 📌 Find the line that starts with "function"
            header_index = None
            for i, line in enumerate(lines):
                if line.strip().startswith('function'):
                    header_index = i
                    break

            if header_index is None:
                print(f"⚠️ Could not find header in {filepath}")
                continue

            # 🧹 Load CSV from the correct row
            df = pd.read_csv(filepath, skiprows=header_index)
            df.columns = [col.strip() for col in df.columns]

            # 🎯 Look for 'Triad' row
            triad_row = df[df['function'].str.strip() == 'Triad']
            if triad_row.empty:
                continue

            max_mbps = float(triad_row.iloc[0]['max_mbytes_per_sec'])
            key = (freq1, freq2)
            perf_dict[key] = perf_dict.get(key, 0) + max_mbps
            count_dict[key] = count_dict.get(key, 0) + 1

        except Exception as e:
            print(f"⚠️ Error processing {filepath}: {e}")
            continue

    output_filename = f"{arch}_perf_{benchmark}.csv"
    with open(output_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['freq1', 'freq2', 'avg_perf'])  # avg_perf in MB/s
        for key in sorted(perf_dict.keys(), key=lambda x: (int(x[0]), int(x[1]))):
            avg_perf = perf_dict[key] / count_dict[key]
            writer.writerow([key[0], key[1], avg_perf])

    return output_filename

def plot_perf_data(arch, benchmark, csv_file):
    df = pd.read_csv(csv_file)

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
    plt.ylabel('Triad Max Bandwidth [MB/s]')
    plt.title(f'Triad Bandwidth vs. Graphics Frequency\n{arch} - {benchmark}')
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

