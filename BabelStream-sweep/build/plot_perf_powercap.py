import pandas as pd
import matplotlib.pyplot as plt
import re
import glob
import csv
import os

benchmarks = ["STREAM"]
architectures = [ "icx32-L4PowerCap", "genoa2-L40PowerCap"]

def extract_perf_data(arch, benchmark):
    perf_dict = {}
    count_dict = {}

    pattern_powercap = re.compile(r'PowerCAP(\d+)W')

    # Look for all *_output.csv files (not .txt)
    files = glob.glob(f"{arch}/*/*_output.csv")

    for filepath in files:
        # Extract power cap from the directory path
        powercap_match = pattern_powercap.search(filepath)
        if not powercap_match:
            print(f"⚠️ Skipping {filepath}: No PowerCAP info found.")
            continue
        powercap = powercap_match.group(1)

        try:
            # Read lines to detect the header row dynamically
            with open(filepath, 'r') as f:
                lines = f.readlines()

            header_index = None
            for i, line in enumerate(lines):
                if line.strip().startswith("function"):
                    header_index = i
                    break

            if header_index is None:
                print(f"⚠️ No 'function' header found in {filepath}")
                continue

            df = pd.read_csv(filepath, skiprows=header_index)
            df.columns = [col.strip() for col in df.columns]

            # Find the 'Triad' row
            triad_row = df[df['function'].str.strip() == 'Triad']
            if triad_row.empty:
                print(f"⚠️ No Triad row in {filepath}")
                continue

            max_mbps = float(triad_row.iloc[0]['max_mbytes_per_sec'])

            perf_dict[powercap] = perf_dict.get(powercap, 0) + max_mbps
            count_dict[powercap] = count_dict.get(powercap, 0) + 1

        except Exception as e:
            print(f"⚠️ Error processing {filepath}: {e}")
            continue

    # Write average performance (MB/s) per powercap to CSV
    output_filename = f"{arch}_perf_powercap_{benchmark}.csv"
    with open(output_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['powercap', 'avg_perf'])  # MB/s
        for key in sorted(perf_dict.keys(), key=lambda x: int(x)):
            avg_perf = perf_dict[key] / count_dict[key]
            writer.writerow([key, avg_perf])

    return output_filename

def plot_perf_data(arch, benchmark, csv_file):
    df = pd.read_csv(csv_file)

    df['powercap'] = pd.to_numeric(df['powercap'], errors='coerce')
    df['avg_perf'] = pd.to_numeric(df['avg_perf'], errors='coerce')
    df = df.dropna(subset=['powercap', 'avg_perf'])

    print(f"📊 Loaded data shape for {arch} - {benchmark}: {df.shape}")
    if not df.empty:
        print(df.head())

    # Sort by power cap
    df = df.sort_values(by='powercap')

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(df['powercap'].to_numpy(), df['avg_perf'].to_numpy(), marker='o', linestyle='-', color='tab:blue')

    plt.xlabel('Power Cap [W]')
    plt.ylabel('Triad Max Bandwidth [MB/s]')
    plt.title(f'Triad Bandwidth vs. Power Cap\n{arch} - {benchmark}')
    plt.grid(True)
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.tight_layout()

    plot_filename = f"{arch}_perf_vs_powercap_{benchmark}.png"
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"📈 Plot saved: {plot_filename}")

def main():
    for arch in architectures:
        for benchmark in benchmarks:
            print(f"🔍 Processing {arch} - {benchmark}")
            csv_file = extract_perf_data(arch, benchmark)
            if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
                plot_perf_data(arch, benchmark, csv_file)
            else:
                print(f"⚠️ No data for {arch} - {benchmark}, skipping plot.")

    print("✅ All plots complete.")

if __name__ == "__main__":
    main()

