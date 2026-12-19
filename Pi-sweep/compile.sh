module load cuda
nvcc -O3 -arch=sm_89 pi_cuda.cu -o pi_cuda # Add -arch=sm_80 for A100 or -arch=sm_86 for A40 or -arch=sm_89 for L4/L40

