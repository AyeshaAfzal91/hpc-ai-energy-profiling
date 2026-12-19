import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import os

# List of benchmarks and architectures to process
benchmarks = ["Pi_cuda"]  # Add more if needed
architectures = ["icx32-L4", "genoa2-L40"]  # Add more GPU architectures if available

for arch in architectures:
    for benchmark in benchmarks:
        output_filename = f"{arch}_output_{benchmark}.csv"
        plot_filename = f"{arch}_power_vs_freq2_{benchmark}.png"

        # Shell command to extract and aggregate power data
        command = f"""
        (echo "freq1,freq2,avg_power"; grep "W" {arch}/*/*powerlog.csv | awk -F', ' 'BEGIN {{
          OFS = ",";
        }}
        {{
          if ($NF ~ /%$/ && $(NF-1) + 0 > 10) {{
            match($1, /Freq([0-9]+)-([0-9]+)/, arr);
            freq1 = arr[1];
            freq2 = arr[2];
            match($1, /_{benchmark}_([^_]+)_/, arr2);
            start_type = arr2[1];
            split($2, power_parts, " ");
            power = power_parts[1] + 0;

            key = freq1 "," freq2 "," start_type;
            power_sum[key] += power;
            count[key]++;
          }}
        }}
        END {{
          for (k in power_sum) {{
            split(k, key_parts, ",");
            avg_power = power_sum[k] / count[k];
            print key_parts[1], key_parts[2], avg_power;
          }}
        }}' | sort -t',' -k2,2n) > {output_filename}
        """

        try:
            # Run shell command
            subprocess.run(command, shell=True, check=True)
            print(f"Data for {arch} - {benchmark} saved to {output_filename}")

            try:
                # Preview first 5 lines of CSV
                with open(output_filename) as f:
                    print("Preview of CSV:")
                    for _ in range(5):
                        print(f.readline().strip())

                # Read the CSV file
                data = pd.read_csv(output_filename, header=0)

                # Rename columns if needed
                expected_cols = ['freq1', 'freq2', 'avg_power']
                if list(data.columns) != expected_cols:
                    print(f"Renaming columns to: {expected_cols}")
                    data.columns = expected_cols

                # Drop malformed rows
                data = data.dropna()

                # Convert frequencies to integers (for clean labels)
                data['freq1'] = data['freq1'].astype(int)
                data['freq2'] = data['freq2'].astype(int)

                print(f"Loaded data shape for {arch} - {benchmark}: {data.shape}")
                print(data.head())

                # Plotting
                plt.figure(figsize=(10, 6))

                for freq1_val in sorted(data['freq1'].unique()):
                    subset = data[data['freq1'] == freq1_val]
                    freq2_np = subset['freq2'].to_numpy()
                    avg_power_np = subset['avg_power'].to_numpy()
                    plt.plot(freq2_np, avg_power_np,
                             marker='o', linestyle='-', label=f'Memory frequency [MHz]={freq1_val}')

                plt.xlabel('Graphics frequency [MHz]')
                plt.ylabel('Average Power [W]')
                plt.title(f'Average Power vs. Graphics frequency for {arch} - {benchmark}')
                plt.xlim(left=0)
                plt.ylim(bottom=0)
                plt.grid(True)
                plt.legend()
                plt.tight_layout()
                plt.savefig(plot_filename, dpi=300)
                plt.close()
                print(f"Plot for {arch} - {benchmark} saved to {plot_filename}")

            except FileNotFoundError:
                print(f"Error: {output_filename} not found for plotting.")
            except pd.errors.EmptyDataError:
                print(f"Warning: {output_filename} is empty for {arch} - {benchmark}. No plot generated.")
            except Exception as e:
                print(f"Error reading or processing {output_filename}: {e}")
                with open(output_filename) as f:
                    print("File content for debugging:")
                    print(f.read())

        except subprocess.CalledProcessError as e:
            print(f"Error running shell command for {arch} - {benchmark}: {e}")

print("Processing and plotting complete for all architectures and benchmarks.")

