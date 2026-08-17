/**
 * @file utils_cuda.cu
 * @brief CUDA-accelerated implementation of 2D Discrete Cosine Transform (DCT) and Quantization.
 *
 * Technical Details:
 * - Leverages SIMT (Single Instruction, Multiple Threads) architecture for massive parallelization.
 * - Utilizes GPU Constant Memory (__constant__) for high-speed Look-Up Table (LUT) broadcasting.
 * - Injects fine-grained std::chrono telemetry to isolate Compute vs. PCIe Communication overheads.
 */

#include "utils.hpp"
#include <iostream>
#include <chrono>

 // ==============================================================================
 // Runtime Error Interceptor (CUDA API Guard)
 // ==============================================================================
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FATAL CUDA EXCEPTION] at: " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " in function: " << func << std::endl;
        exit(EXIT_FAILURE);
    }
}

// ==============================================================================
// Device Constant Memory Allocation (L1 Cache Optimized)
// Broadcasting these LUTs from Constant Memory dramatically reduces memory latency
// compared to fetching from Global VRAM during the DCT iterations.
// ==============================================================================
__constant__ float d_COS_LUT[8][8];
__constant__ float d_C_LUT[8];

// ==============================================================================
// Host Subroutine: LUT VRAM Initialization
// ==============================================================================
void copy_constants_to_gpu() {
    // Explicitly reference the externally defined Host LUTs (from utils.cpp)
    extern const float COS_LUT[8][8];
    extern const float C_LUT[8];

    // Transfer LUT matrices from CPU RAM directly into GPU Constant Memory
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_COS_LUT, COS_LUT, 64 * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_C_LUT, C_LUT, 8 * sizeof(float)));
}

// ==============================================================================
// SIMT Kernel: Forward 2D-DCT & Quantization Fusion
// Thread Topology: Each Thread Block maps exactly to one 8x8 image macroblock.
// Total of 64 threads per block, where each thread computes a single DCT coefficient.
// ==============================================================================
__global__ void forward_dct_quantize_kernel(const float* input, float* output, const float* q_table, int width, int height) {
    // Determine the absolute spatial coordinates (x, y) of the current thread in the global image grid
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Spatial boundary guard to prevent invalid memory access on non-aligned image edges
    if (x >= width || y >= height) return;

    // Determine the local spectral coordinates (u, v) within the current 8x8 macroblock
    int u = threadIdx.x;
    int v = threadIdx.y;

    // Anchor coordinates for the top-left pixel of the current macroblock
    int start_x = blockIdx.x * blockDim.x;
    int start_y = blockIdx.y * blockDim.y;

    // --- Phase 1: Forward 2D Discrete Cosine Transform (DCT) ---
    // Mathematical Formulation: 
    // F(u,v) = 0.25 * C(u) * C(v) * sum_{x=0}^{7} sum_{y=0}^{7} f(x,y) * cos[...] * cos[...]
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            int pixel_x = start_x + i;
            int pixel_y = start_y + j;

            // Extract spatial domain pixel and apply DC level shifting (-128)
            float pixel_val = input[pixel_y * width + pixel_x] - 128.0f;

            // Compute spectral frequency sum leveraging ultra-fast Constant Memory broadcasting
            sum += pixel_val * d_COS_LUT[i][u] * d_COS_LUT[j][v];
        }
    }

    // Apply scaling factors C(u) and C(v) to finalize the DCT coefficient
    float dct_val = 0.25f * d_C_LUT[u] * d_C_LUT[v] * sum;

    // --- Phase 2: Lossy Quantization ---
    // Fetch the target quantization step for this specific spectral frequency (u, v)
    float q_step = q_table[v * 8 + u];

    // Apply GPU-optimized rounding intrinsic (roundf) to truncate high-frequency floating point data
    float quantized_val = roundf(dct_val / q_step);

    // Commit the quantized coefficient back to Global VRAM
    output[y * width + x] = quantized_val;
}

// ==============================================================================
// Host Wrapper: Execution Orchestrator & Telemetry Collector
// ==============================================================================
void run_dct_quantize_on_gpu(const std::vector<float>& h_input,
    std::vector<float>& h_output,
    const float* h_q_table,
    int width, int height,
    double& out_time_comp,
    double& out_time_comm) {

    int size = width * height * sizeof(float);
    int q_size = 64 * sizeof(float);

    float* d_input, * d_output, * d_q_table;

    // -------------------------------------------------------------------------
    // [Communication Segment] Host -> Device Memory Allocation & PCIe Transfer
    // -------------------------------------------------------------------------
    auto comm_start = std::chrono::high_resolution_clock::now();

    // Allocate contiguous blocks in GPU Global VRAM
    CHECK_CUDA_ERROR(cudaMalloc(&d_input, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_output, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_q_table, q_size));

    // Dispatch data from Host RAM across the PCIe bus to Device VRAM
    CHECK_CUDA_ERROR(cudaMemcpy(d_input, h_input.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_q_table, h_q_table, q_size, cudaMemcpyHostToDevice));

    auto comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();

    // -------------------------------------------------------------------------
    // [Computation Segment] SIMT Kernel Launch & Execution
    // -------------------------------------------------------------------------
    // Topology definition: Strict 8x8 Thread Blocks mapping natively to DCT logic
    dim3 blockSize(8, 8);
    // Grid size calculates total macroblocks, ceiling division guards edge alignment
    dim3 gridSize((width + 7) / 8, (height + 7) / 8);

    auto comp_start = std::chrono::high_resolution_clock::now();

    // Launch asynchronous compute kernel
    forward_dct_quantize_kernel << <gridSize, blockSize >> > (d_input, d_output, d_q_table, width, height);

    // Validate launch configuration safety
    CHECK_CUDA_ERROR(cudaGetLastError());

    // CRITICAL: Force Host thread to block until all GPU SMs complete execution.
    // Without this, the CPU timer would stop immediately before the GPU actually finishes the math.
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    auto comp_end = std::chrono::high_resolution_clock::now();
    out_time_comp += std::chrono::duration<double>(comp_end - comp_start).count();

    // -------------------------------------------------------------------------
    // [Communication Segment] Device -> Host PCIe Transfer & VRAM Deallocation
    // -------------------------------------------------------------------------
    comm_start = std::chrono::high_resolution_clock::now();

    // Retrieve processed coefficients from VRAM back to Host RAM
    CHECK_CUDA_ERROR(cudaMemcpy(h_output.data(), d_output, size, cudaMemcpyDeviceToHost));

    // Prevent VRAM memory leaks
    CHECK_CUDA_ERROR(cudaFree(d_input));
    CHECK_CUDA_ERROR(cudaFree(d_output));
    CHECK_CUDA_ERROR(cudaFree(d_q_table));

    comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();
}