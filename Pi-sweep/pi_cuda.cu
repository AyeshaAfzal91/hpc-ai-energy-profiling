#include <iostream>
#include <cmath>
#include <cuda_runtime.h>

// CUDA kernel with shared memory reduction to reduce atomicAdd contention
__global__ void pi_kernel(double* result, long long nSteps, double step) {
    extern __shared__ double shared_sum[];  // shared memory for partial sums

    unsigned int tid = threadIdx.x;
    unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int totalThreads = gridDim.x * blockDim.x;

    double local_sum = 0.0;

    // Each thread processes multiple steps spaced by total threads
    for (long long i = global_tid; i < nSteps; i += totalThreads) {
        double x = (i + 0.5) * step;
        local_sum += 4.0 / (1.0 + x * x);
    }

    shared_sum[tid] = local_sum;
    __syncthreads();

    // Parallel reduction in shared memory to sum partial sums within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Only thread 0 in block updates global sum atomically
    if (tid == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

int main() {
    // Increase integration steps for longer runtime & higher utilization
    long long nSteps = 1000000000000LL;  // 1 trillion steps
    double step = 1.0 / static_cast<double>(nSteps);

    double* d_sum;
    cudaMallocManaged(&d_sum, sizeof(double));
    *d_sum = 0.0;

    int blockSize = 512;
    int numBlocks = 4096;  // adjust based on GPU SM count (A40 has 48 SMs and A100 has 108 SMs))

    // CUDA event timing setup
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // Launch kernel with shared memory size = blockSize * sizeof(double)
    pi_kernel<<<numBlocks, blockSize, blockSize * sizeof(double)>>>(d_sum, nSteps, step);
    cudaDeviceSynchronize();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    double pi = (*d_sum) * step;

    std::cout.precision(15);
    std::cout << "Approximate value of pi: " << pi << std::endl;
    std::cout << "Execution time (ms): " << milliseconds << std::endl;
    std::cout << "Execution time (s): " << milliseconds / 1000.0 << std::endl;

    cudaFree(d_sum);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}

