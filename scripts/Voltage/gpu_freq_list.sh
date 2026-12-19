#!/bin/bash -l
#SBATCH --job-name=gmx-multi-bench
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --time=24:00:00
#SBATCH --output=gmx-bench-%j.out
#SBATCH --export=ALL

module load cuda nvhpc gromacs/2024.4-gcc11.2.0-mkl-cuda # for alex

# Get the supported clocks and store them
SUPPORTED_CLOCKS=$(nvidia-smi -q -i 0 -d SUPPORTED_CLOCKS)

# Initialize clock list
CLOCK_LIST=()

# Extract the Memory clocks (numeric part only)
MEM_CLOCKS=$(echo "$SUPPORTED_CLOCKS" | grep -oP "Memory\s+:\s+\K[0-9]+")

# Extract the Graphics clocks (numeric part only)
GFX_CLOCKS=$(echo "$SUPPORTED_CLOCKS" | grep -oP "Graphics\s+:\s+\K[0-9]+")

# Combine the memory and graphics clocks in pairs, with quotes
for mem_clock in $MEM_CLOCKS; do
    for gfx_clock in $GFX_CLOCKS; do
        CLOCK_LIST+=("\"${mem_clock},${gfx_clock}\"")  # Add quotes around the pair
    done
done

# Write the results to the supported_clocks.txt file
printf "%s\n" "${CLOCK_LIST[@]}" > supported_clocks.txt

# Final output message
echo "Clocks have been written to supported_clocks.txt in the format \"memory,graphics\""
