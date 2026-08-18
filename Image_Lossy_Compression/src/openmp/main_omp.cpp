/**
 * @file main_omp.cpp
 * @brief OpenMP-Accelerated Implementation of Lossy Image Compression.
 *
 * @details
 * Architectural paradigm: Shared Memory Multiprocessing (SMP).
 * Exploits low-latency zero-copy memory access and unified cache coherency.
 * Strictly enforces a 3-Tier Fine-Grained Profiling methodology:
 *   1. T_kernel: CPU SIMD/Vectorized execution (RGB->YCbCr, 2D-DCT, Quantization).
 *   2. T_rle:    Coarse-grained parallel execution of Run-Length Encoding.
 *   3. T_comm:   Communication overhead (Strictly 0.0s intrinsically for OpenMP SMP).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <algorithm> // Required for std::clamp
#include <cmath>     // Required for std::floor
#include <omp.h>
#include "utils.hpp"
#include "stb_image.h"

namespace fs = std::filesystem;

// =============================================================================
// Data Structures & Memory Layouts
// =============================================================================

#pragma pack(push, 1)
/**
 * @brief Standardized bitstream header for the custom JPEG format.
 * @note Struct is packed to 1-byte alignment to guarantee cross-platform
 *       memory layout consistency and prevent ABI padding corruption.
 */
struct MyJpegHeader {
    int width;
    int height;
    int quality_scale;
};
#pragma pack(pop)

// Immutable standard quantization matrices linked from utils.cpp
extern const float STD_QUANT_TABLE[64];
extern const float STD_CHROMA_QUANT_TABLE[64];

// =============================================================================
// Pipeline Modules
// =============================================================================

/**
 * @brief Loads image payload from disk and executes Embarrassingly Parallel color conversion.
 *
 * @param filepath Target artifact location on disk.
 * @param out_Y Reference to Luma component buffer.
 * @param out_Cb Reference to Chroma-Blue component buffer.
 * @param out_Cr Reference to Chroma-Red component buffer.
 * @param out_width Sanitized image width (truncated to 8x8 macroblock boundary).
 * @param out_height Sanitized image height (truncated to 8x8 macroblock boundary).
 * @param out_conversion_time Profiling accumulator strictly for compute (excludes I/O).
 * @return true if successful, false on I/O fault.
 */
bool load_image_from_file(const char* filepath,
    std::vector<float>& out_Y,
    std::vector<float>& out_Cb,
    std::vector<float>& out_Cr,
    int& out_width, int& out_height,
    double& out_conversion_time) {

    int img_w, img_h, channels;

    // [I/O Phase - Unprofiled] Strictly serial disk read and decompression
    unsigned char* data = stbi_load(filepath, &img_w, &img_h, &channels, 3);
    if (!data) return false;

    // Spatial truncation to prevent macroblock boundary faults during DCT
    out_width = img_w - (img_w % 8);
    out_height = img_h - (img_h % 8);
    int total_elements = out_width * out_height;

    out_Y.resize(total_elements);
    out_Cb.resize(total_elements);
    out_Cr.resize(total_elements);

    // [Compute Phase - Profiled] Pixel-wise Color Space Conversion (RGB -> YCbCr)
    double t_start = omp_get_wtime();

    // CRITICAL ARCHITECTURE FIX: Manual Loop Flattening to bypass MSVC OpenMP 2.0 limits.
    // Instead of using collapse(2), we flatten the 2D image grid into a 1D linear array.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; ++i) {
        int y = i / out_width;
        int x = i % out_width;

        int src_idx = (y * img_w + x) * 3;
        int dest_idx = i; // Identical to y * out_width + x

        float R = data[src_idx];
        float G = data[src_idx + 1];
        float B = data[src_idx + 2];

        out_Y[dest_idx] = 0.299f * R + 0.587f * G + 0.114f * B;
        out_Cb[dest_idx] = -0.1687f * R - 0.3313f * G + 0.5f * B + 128.0f;
        out_Cr[dest_idx] = 0.5f * R - 0.4187f * G - 0.0813f * B + 128.0f;
    }

    double t_end = omp_get_wtime();
    out_conversion_time = t_end - t_start;

    stbi_image_free(data); // Deallocate raw RGB host memory
    return true;
}

// =============================================================================
// Primary Orchestrator (SMP Execution)
// =============================================================================

int main(int argc, char** argv) {
    // --- Phase 0: CLI Validation ---
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid topology arguments.\n"
            << "Usage: " << argv[0] << " <input_dir> <output_dir> <quality_factor>\n";
        return EXIT_FAILURE;
    }

    const std::string input_dir = argv[1];
    const std::string output_dir = argv[2];
    int quality_factor = 0;

    try {
        quality_factor = std::stoi(argv[3]);
        if (quality_factor <= 0 || quality_factor > 100) {
            throw std::out_of_range("Quality scalar must be strictly bounded between (0, 100].");
        }
    }
    catch (const std::exception& e) {
        std::cerr << "[FATAL] Invalid scalar constraint: " << argv[3] << " (" << e.what() << ")\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(input_dir)) {
        std::cerr << "[FATAL] Input payload directory unreachable: " << input_dir << "\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    std::cout << "[HPC Pipeline] Booting OpenMP Batch Processing (Shared Memory Architecture)..." << std::endl;

    // --- Phase 1: Batch Workload Processing ---
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        const std::string filepath = entry.path().string();
        const std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;
        double conversion_time = 0.0;

        if (!load_image_from_file(filepath.c_str(), input_Y, input_Cb, input_Cr, width, height, conversion_time)) {
            std::cerr << "[ERROR] Artifact corruption or dimension fault detected in: " << filename << std::endl;
            continue;
        }

        // --- Phase 2: Adaptive Quantization Matrix Formulation ---
        const int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);

        float scaled_q_table_Y[64];
        float scaled_q_table_C[64];

        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        // --- Phase 3: Host Memory Pre-allocation ---
        std::vector<float> quantized_Y(total_elements, 0.0f);
        std::vector<float> quantized_Cb(total_elements, 0.0f);
        std::vector<float> quantized_Cr(total_elements, 0.0f);

        const int max_threads = omp_get_max_threads();

        // Thread-local Storage (TLS) for RLE bitstreams to fundamentally eradicate 
        // False Sharing and mutual exclusion (Mutex) locking overhead.
        std::vector<std::vector<RLE_Token>> bitstreams_Y(max_threads);
        std::vector<std::vector<RLE_Token>> bitstreams_Cb(max_threads);
        std::vector<std::vector<RLE_Token>> bitstreams_Cr(max_threads);

        // =====================================================================
        // 3-Tier Profiling Initialization
        // =====================================================================
        double time_kernel_s = conversion_time; // Pre-load T_kernel with parallel conversion time
        double time_rle_s = 0.0;
        double time_comm_s = 0.0; // Intrinsically zero for SMP zero-copy access

        // ---------------------------------------------------------------------
        // Tier 1 Execution: Compute-Intensive Kernel (2D-DCT & Quantization)
        // ---------------------------------------------------------------------
        double t_start = omp_get_wtime();

        // CRITICAL ARCHITECTURE FIX: Manual Loop Flattening for DCT
        const int blocks_x = width / 8;
        const int blocks_y = height / 8;
        const int total_blocks = blocks_x * blocks_y;

#pragma omp parallel for schedule(static)
        for (int b = 0; b < total_blocks; ++b) {
            int y = (b / blocks_x) * 8;
            int x = (b % blocks_x) * 8;

            forward_dct_quantize_block(input_Y, quantized_Y, scaled_q_table_Y, width, x, y);
            forward_dct_quantize_block(input_Cb, quantized_Cb, scaled_q_table_C, width, x, y);
            forward_dct_quantize_block(input_Cr, quantized_Cr, scaled_q_table_C, width, x, y);
        }

        double t_end = omp_get_wtime();
        time_kernel_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 2 Execution: Run-Length Encoding (Coarse-Grained Parallelism)
        // ---------------------------------------------------------------------
        t_start = omp_get_wtime();

        // 1D Linear Domain Decomposition ensures continuous caching behavior
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int num_threads = omp_get_num_threads();

            const int chunk_size = total_elements / num_threads;
            const int start_idx = tid * chunk_size;
            const int end_idx = (tid == num_threads - 1) ? total_elements : start_idx + chunk_size;

            encode_slice_rle(quantized_Y, bitstreams_Y[tid], start_idx, end_idx);
            encode_slice_rle(quantized_Cb, bitstreams_Cb[tid], start_idx, end_idx);
            encode_slice_rle(quantized_Cr, bitstreams_Cr[tid], start_idx, end_idx);
        }

        t_end = omp_get_wtime();
        time_rle_s = t_end - t_start;

        // ---------------------------------------------------------------------
        // Phase 4: Telemetry Aggregation & Standard Out
        // ---------------------------------------------------------------------
        long long total_tokens = 0;
        for (int t = 0; t < max_threads; ++t) {
            total_tokens += bitstreams_Y[t].size() + bitstreams_Cb[t].size() + bitstreams_Cr[t].size();
        }

        const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
        const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);
        const double throughput_mps = megapixels / (total_pipeline_time > 0.0 ? total_pipeline_time : 1e-9);

        std::cout << std::fixed << std::setprecision(6)
            << "Processed: " << filename
            << " | Kernel_s: " << time_kernel_s
            << " | RLE_s: " << time_rle_s
            << " | Comm_s: " << time_comm_s
            << " | Throughput: " << throughput_mps << " MP/s"
            << " | Compression Ratio: " << compression_ratio << "x\n";

        // ---------------------------------------------------------------------
        // Phase 5: Host-Side I/O Serialization (Binary Write)
        // ---------------------------------------------------------------------
        std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_omp.myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            /// @brief Anonymous lambda to sequentially serialize Thread-Local Storage structures.
            auto write_channel_bitstream = [&](const std::vector<std::vector<RLE_Token>>& channel_streams) {
                for (int t = 0; t < max_threads; ++t) {
                    int token_count = channel_streams[t].size();
                    out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                    if (token_count > 0) {
                        out_file.write(reinterpret_cast<const char*>(channel_streams[t].data()), token_count * sizeof(RLE_Token));
                    }
                }
                };

            write_channel_bitstream(bitstreams_Y);
            write_channel_bitstream(bitstreams_Cb);
            write_channel_bitstream(bitstreams_Cr);

            out_file.close();
        }
        else {
            std::cerr << "[FATAL] I/O Exception: Write permission denied for: " << out_filepath << std::endl;
        }
    }

    return 0; // Graceful termination
}