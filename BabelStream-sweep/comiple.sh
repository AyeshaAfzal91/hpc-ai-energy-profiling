module load cmake cuda
mkdir -p build && cd build
cmake .. -DMODEL=cuda -DCUDA_ARCH=sm_89 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$(which nvcc)
