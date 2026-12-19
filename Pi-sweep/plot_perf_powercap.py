import pandas as pd
import matplotlib.pyplot as plt
import re
import glob
import csv
import os

benchmarks = ["Pi_cuda"]  # "2md_start0", "FL_md1_berendsen", "PI_large_test", "eag1", "rnanvt", "stmv_pme_nvt", "system7_KP"
architectures = ["icx32-L4PowerCap", "genoa2-L40PowerCap"]

def extract_perf_data(arch, benchmark):
    perf_dict = {}
    count_dict = {}

    pattern_powercap = re.compile(r'PowerCAP(\d+)W')
    pattern_time = re.compile(r'Execution time \(s\):\s*([\d.]+)')

    # Find all *_output.txt files instead of perflog.log
    files = glob.glob(f"{arch}/*/*_output.txt")

    for filepath in files:
        # Extract powercap from filepath or directory name
        powercap_match = pattern_powercap.search(filepath)
        if not powercap_match:
            continue
        powercap = powercap_match.group(1)

        # Read file line by line looking for Execution time
        with open(filepath, 'r') as f:
            for line in f:
                time_match = pattern_time.search(line)
                if time_match:
                    exec_time = float(time_match.group(1))
                    if exec_time > 0:
                        perf = 1e12 / exec_time  # Performance in it/s
                        perf_dict[powercap] = perf_dict.get(powercap, 0) + perf
                        count_dict[powercap] = count_dict.get(powercap, 0) + 1
                    break  # stop after first match

    # Write averages to CSV, converting to Git/s
    output_filename = f"{arch}_perf_powercap_{benchmark}.csv"
    with open(output_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['powercap', 'avg_perf'])
        for key in sorted(perf_dict.keys(), key=lambda x: int(x)):
            avg_perf = perf_dict[key] / count_dict[key]
            avg_perf_git = avg_perf / 1e9  # Convert to Git/s
            writer.writerow([key, avg_perf_git])

    return output_filename

def plot_perf_data(arch, benchmark, csv_file):
    df = pd.read_csv(csv_file)
    df['powercap'] = pd.to_numeric(df['powercap'], errors='coerce')
    df['avg_perf'] = pd.to_numeric(df['avg_perf'], errors='coerce')
    df = df.dropna(subset=['powercap', 'avg_perf'])

    print(f"📊 Loaded data shape for {arch} - {benchmark}: {df.shape}")
    if not df.empty:
        print(df.head())

    plt.figure(figsize=(10, 6))
    plt.plot(df['powercap'].to_numpy(), df['avg_perf'].to_numpy(), marker='o', linestyle='-')

    plt.xlabel('Power Cap [W]')
    plt.ylabel('Average Performance [Git/s]')
    plt.title(f'Performance vs. Power Cap\n{arch} - {benchmark}')
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.tight_layout()

    plot_filename = f"{arch}_perf_vs_powercap_{benchmark}.png"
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

