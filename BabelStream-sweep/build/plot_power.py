import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import os

benchmarks = [ "STREAM" ] #"FL_md1_berendsen", "PI_large_test", "eag1", "rnanvt", "stmv_pme_nvt", "system7_KP"]
architectures = [ "icx32-L4", "genoa2-L40"]  # Extend if needed

for arch in architectures:
    for benchmark in benchmarks:
        output_filename = f"{arch}_output_{benchmark}.csv"
        plot_filename = f"{arch}_power_vs_freq2_{benchmark}.png"

        command = f"""
        grep "W" {arch}/*/*powerlog.csv | awk -F', ' 'BEGIN {{
          OFS = ",";
        }}
        {{
          if ($NF ~ /%$/ && $(NF-1) + 0 > 50) {{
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
          print "freq1,freq2,avg_power";
          for (k in power_sum) {{
            split(k, key_parts, ",");
            avg_power = power_sum[k] / count[k];
            print key_parts[1], key_parts[2], avg_power;
          }}
        }}' | sort -t',' -k2,2n > {output_filename}
        """

        # Run the command
        try:
            subprocess.run(command, shell=True, check=True)
            print(f"Data for {arch} - {benchmark} saved to {output_filename}")

            try:
                data = pd.read_csv(output_filename)
                print(f"Loaded data shape for {arch} - {benchmark}: {data.shape}")
                print(data.head())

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

        except subprocess.CalledProcessError as e:
            print(f"Error running command for {arch} - {benchmark}: {e}")
        except FileNotFoundError:
            print(f"Error: grep could not find files for {arch} - {benchmark}.")

print("Processing and plotting complete for all architectures and benchmarks.")

