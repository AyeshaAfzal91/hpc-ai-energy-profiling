import pandas as pd
import matplotlib.pyplot as plt
import subprocess

benchmarks = ["STREAM" ] #"2md_start0", "FL_md1_berendsen", "PI_large_test", "eag1", "rnanvt", "stmv_pme_nvt", "system7_KP"]
architectures = [ "icx32-L4PowerCap", "genoa2-L40PowerCap"]  # Extend if needed

for arch in architectures:
    for benchmark in benchmarks:
        output_filename = f"{arch}_output_{benchmark}.csv"
        plot_filename = f"{arch}_power_vs_powercap_{benchmark}.png"

        command = f"""
        grep "W" {arch}/*/*powerlog.csv | awk -F', ' 'BEGIN {{
          OFS = ",";
        }}
        {{
          match($1, /PowerCAP([0-9]+)W/, arr);
          powercap = arr[1];
          split($2, power_parts, " ");
          power = power_parts[1] + 0;

          if (power > 50) {{
            power_sum[powercap] += power;
            count[powercap]++;
          }}
        }}
        END {{
          print "powercap,avg_power";
          for (pc in power_sum) {{
            avg_power = power_sum[pc] / count[pc];
            print pc, avg_power;
          }}
        }}' | sort -t',' -k1,1n > {output_filename}
        """

        try:
            subprocess.run(command, shell=True, check=True)
            print(f"Data for {arch} - {benchmark} saved to {output_filename}")

            # Clean CSV: Remove any lines before the header, keep first header, then valid data only
            with open(output_filename, 'r') as f:
                lines = f.readlines()

            cleaned_lines = []
            header_found = False
            for line in lines:
                if 'powercap' in line.lower():
                    cleaned_lines.append(line)
                    header_found = True
                else:
                    if header_found and len(line.strip().split(',')) == 2:
                        cleaned_lines.append(line)

            with open(output_filename, 'w') as f:
                f.writelines(cleaned_lines)

            # Load cleaned CSV
            data = pd.read_csv(output_filename)

            print(f"Loaded data shape for {arch} - {benchmark}: {data.shape}")
            print(data.head())

            plt.figure(figsize=(10, 6))

            powercap_vals = data['powercap'].astype(int).to_numpy()
            avg_power_vals = data['avg_power'].to_numpy()

            plt.plot(powercap_vals, avg_power_vals, marker='o', linestyle='-')

            plt.xlabel('Power Cap [W]')
            plt.ylabel('Average Power [W]')
            plt.title(f'Average Power vs. Power Cap for {arch} - {benchmark}')
            plt.xlim(left=0)
            plt.ylim(bottom=0)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plot_filename, dpi=300)
            plt.close()
            print(f"Plot for {arch} - {benchmark} saved to {plot_filename}")

        except subprocess.CalledProcessError as e:
            print(f"Error running command for {arch} - {benchmark}: {e}")
        except FileNotFoundError:
            print(f"Error: grep could not find files for {arch} - {benchmark}.")
        except pd.errors.EmptyDataError:
            print(f"Warning: {output_filename} is empty for {arch} - {benchmark}. No plot generated.")

print("Processing and plotting complete for all architectures and benchmarks.")

