/**
 * @file utils_cuda.cu
 * @brief CUDA-Accelerated SIMT Implementation of Color Conversion, 2D-DCT, and Quantization.
 *
 * @details
 * Architectural paradigm: SIMT (Single Instruction, Multiple Threads).
 * Highlights:
 * - Exploits GPU __constant__ memory for ultra-low latency, broadcast-based LUT lookups.
 * - Enforces contiguous thread-block mapping to ensure uncoalesced memory penalties are minimized.
 * - Instruments distinct std::chrono boundaries to isolate PCIe bandwidth limits from actual
 *   Arithmetic Logic Unit (ALU) execution time.
 */

#include "utils.hpp"
#include <iostream>
#include <chrono>
#include "stb_image.h"

 // ==============================================================================
 // Runtime Error Interceptor (CUDA API Guard)
 // ==============================================================================

 /**
  * @brief Validates CUDA API execution and halts process on critical failure.
  */
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FATAL CUDA EXCEPTION] at: " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " in function: " << func << std::endl;
        exit(EXIT_FAILURE);
    }
}

// Localized macro to enforce file/line tracking without cluttering the business logic
#define CHECK_CUDA_ERROR(val) check((val), #val, __FILE__, __LINE__)

// ==============================================================================
// Device Constant Memory Allocation (__constant__)
// ==============================================================================
// Stored in specialized VRAM optimized for uniform caching and L1 broadcasting.
// Drastically mitigates memory stall cycles during high-frequency DCT matrix reads.

__constant__ float d_COS_LUT[8][8];
__constant__ float d_C_LUT[8];

// ==============================================================================
// Host Subroutine: Device VRAM Initialization
// ==============================================================================

void copy_constants_to_gpu() {
    // Explicitly reference the immutable Host LUTs defined in utils.cpp
    extern const float COS_LUT[8][8];
    extern const float C_LUT[8];

    // Push invariant matrices across PCIe directly into GPU Constant Memory space
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_COS_LUT, COS_LUT, 64 * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_C_LUT, C_LUT, 8 * sizeof(float)));
}

// ==============================================================================
// SIMT Compute Kernels
// ==============================================================================

/**
 * @brief Executes embarrassingly parallel pixel-wise color space conversion.
 *
 * @note Thread topology ensures coalesced global memory access.
 */
__global__ void rgb_to_ycbcr_kernel(const unsigned char* d_rgb, float* d_Y, float* d_Cb, float* d_Cr, int width, int height, int img_w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int src_idx = (y * img_w + x) * 3;
        int dest_idx = y * width + x;

        // Fetch RGB tuple
        float R = d_rgb[src_idx];
        float G = d_rgb[src_idx + 1];
        float B = d_rgb[src_idx + 2];

        // Rec. 601 Luma/Chroma floating-point transformations
        d_Y[dest_idx] = 0.299f * R + 0.587f * G + 0.114f * B;
        d_Cb[dest_idx] = -0.1687f * R - 0.3313f * G + 0.5f * B + 128.0f;
        d_Cr[dest_idx] = 0.5f * R - 0.4187f * G - 0.0813f * B + 128.0f;
    }
}

/**
 * @brief Fused Forward 2D-DCT and Quantization Kernel.
 *
 * @note Topology: 1 Thread Block strictly equals 1 (8x8) Macroblock.
 *       64 threads per block synchronously compute 64 spectral coefficients.
 */
__global__ void forward_dct_quantize_kernel(const float* input, float* output, const float* q_table, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary guard for unaligned matrix resolution
    if (x >= width || y >= height) return;

    // Spectral index within the targeted 8x8 macroblock
    int u = threadIdx.x;
    int v = threadIdx.y;

    // Anchor coordinates establishing the top-left origin of the macroblock
    int start_x = blockIdx.x * blockDim.x;
    int start_y = blockIdx.y * blockDim.y;

    // --- Phase 1: Forward 2D Discrete Cosine Transform (DCT) ---
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            int pixel_x = start_x + i;
            int pixel_y = start_y + j;

            // DC level shifting to center the spatial spectrum
            float pixel_val = input[pixel_y * width + pixel_x] - 128.0f;

            // Accumulate spatial frequency targeting Constant Memory
            sum += pixel_val * d_COS_LUT[i][u] * d_COS_LUT[j][v];
        }
    }

    // Apply normalization factors
    float dct_val = 0.25f * d_C_LUT[u] * d_C_LUT[v] * sum;

    // --- Phase 2: Lossy Quantization ---
    float q_step = q_table[v * 8 + u];

    // Hardware-intrinsic roundf() truncates floating-point residuals efficiently
    float quantized_val = roundf(dct_val / q_step);

    // Commit coefficient to Global VRAM
    output[y * width + x] = quantized_val;
}

// ==============================================================================
// Host Wrappers: Pipeline Orchestration & Telemetry
// ==============================================================================

void load_image_and_convert_on_gpu(const char* filepath,
    std::vector<float>& out_Y,
    std::vector<float>& out_Cb,
    std::vector<float>& out_Cr,
    int& out_width, int& out_height,
    double& out_time_kernel,
    double& out_time_comm) {

    int img_w, img_h, channels;

    // [I/O Phase - Unprofiled] Strictly serial Host-side disk read
    unsigned char* h_rgb = stbi_load(filepath, &img_w, &img_h, &channels, 3);
    if (!h_rgb) {
        std::cerr << "[ERROR] CUDA Host Wrapper failed to decode image footprint." << std::endl;
        return;
    }

    // Truncate to align with 8x8 DCT grid parameters
    out_width = img_w - (img_w % 8);
    out_height = img_h - (img_h % 8);
    int total_elements = out_width * out_height;

    out_Y.resize(total_elements);
    out_Cb.resize(total_elements);
    out_Cr.resize(total_elements);

    // -------------------------------------------------------------------------
    // [Communication Segment] Host -> Device (PCIe Initialization)
    // -------------------------------------------------------------------------
    auto comm_start = std::chrono::high_resolution_clock::now();

    unsigned char* d_rgb;
    float* d_Y, * d_Cb, * d_Cr;

    // Strictly protected memory allocations
    CHECK_CUDA_ERROR(cudaMalloc(&d_rgb, img_w * img_h * 3 * sizeof(unsigned char)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Y, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Cb, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Cr, total_elements * sizeof(float)));

    CHECK_CUDA_ERROR(cudaMemcpy(d_rgb, h_rgb, img_w * img_h * 3 * sizeof(unsigned char), cudaMemcpyHostToDevice));

    auto comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();

    // -------------------------------------------------------------------------
    // [Computation Segment] SIMT Kernel Launch
    // -------------------------------------------------------------------------
    auto kernel_start = std::chrono::high_resolution_clock::now();

    dim3 block(16, 16);
    dim3 grid((out_width + block.x - 1) / block.x, (out_height + block.y - 1) / block.y);

    rgb_to_ycbcr_kernel << <grid, block >> > (d_rgb, d_Y, d_Cb, d_Cr, out_width, out_height, img_w);
    CHECK_CUDA_ERROR(cudaGetLastError()); // Validate kernel submission

    // Enforce Host block to accurately profile Device execution time
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    auto kernel_end = std::chrono::high_resolution_clock::now();
    out_time_kernel += std::chrono::duration<double>(kernel_end - kernel_start).count();

    // -------------------------------------------------------------------------
    // [Communication Segment] Device -> Host (PCIe Retrieve & Destruct)
    // -------------------------------------------------------------------------
    comm_start = std::chrono::high_resolution_clock::now();

    CHECK_CUDA_ERROR(cudaMemcpy(out_Y.data(), d_Y, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(out_Cb.data(), d_Cb, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(out_Cr.data(), d_Cr, total_elements * sizeof(float), cudaMemcpyDeviceToHost));

    comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();

    // Eliminate VRAM leaks
    CHECK_CUDA_ERROR(cudaFree(d_rgb));
    CHECK_CUDA_ERROR(cudaFree(d_Y));
    CHECK_CUDA_ERROR(cudaFree(d_Cb));
    CHECK_CUDA_ERROR(cudaFree(d_Cr));
    stbi_image_free(h_rgb);
}

void run_dct_quantize_on_gpu(const std::vector<float>& h_input,
    std::vector<float>& h_output,
    const float* h_q_table,
    int width, int height,
    double& out_time_kernel,
    double& out_time_comm) {

    int size = width * height * sizeof(float);
    int q_size = 64 * sizeof(float);

    float* d_input, * d_output, * d_q_table;

    // -------------------------------------------------------------------------
    // [Communication Segment] Host -> Device Memory Allocation & PCIe Transfer
    // -------------------------------------------------------------------------
    auto comm_start = std::chrono::high_resolution_clock::now();

    CHECK_CUDA_ERROR(cudaMalloc(&d_input, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_output, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_q_table, q_size));

    CHECK_CUDA_ERROR(cudaMemcpy(d_input, h_input.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_q_table, h_q_table, q_size, cudaMemcpyHostToDevice));

    auto comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();

    // -------------------------------------------------------------------------
    // [Computation Segment] SIMT Kernel Launch & Execution
    // -------------------------------------------------------------------------
    // Topology definition: Strict 8x8 Thread Blocks mapping natively to DCT logic
    dim3 blockSize(8, 8);
    dim3 gridSize((width + 7) / 8, (height + 7) / 8);

    auto comp_start = std::chrono::high_resolution_clock::now();

    forward_dct_quantize_kernel << <gridSize, blockSize >> > (d_input, d_output, d_q_table, width, height);
    CHECK_CUDA_ERROR(cudaGetLastError()); // Validate kernel submission

    // Enforce Host block to accurately profile Device execution time
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    auto comp_end = std::chrono::high_resolution_clock::now();
    out_time_kernel += std::chrono::duration<double>(comp_end - comp_start).count();

    // -------------------------------------------------------------------------
    // [Communication Segment] Device -> Host PCIe Transfer & VRAM Deallocation
    // -------------------------------------------------------------------------
    comm_start = std::chrono::high_resolution_clock::now();

    CHECK_CUDA_ERROR(cudaMemcpy(h_output.data(), d_output, size, cudaMemcpyDeviceToHost));

    CHECK_CUDA_ERROR(cudaFree(d_input));
    CHECK_CUDA_ERROR(cudaFree(d_output));
    CHECK_CUDA_ERROR(cudaFree(d_q_table));

    comm_end = std::chrono::high_resolution_clock::now();
    out_time_comm += std::chrono::duration<double>(comm_end - comm_start).count();
}