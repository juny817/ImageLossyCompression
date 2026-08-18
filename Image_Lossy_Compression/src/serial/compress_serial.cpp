/**
 * @file main_serial.cpp
 * @brief Pure Serial Implementation of the HPC Lossy Image Compression Pipeline.
 *
 * @details
 * Architectural paradigm: Single-Threaded Von Neumann execution model.
 * Serves strictly as the absolute Amdahl's Law baseline (T_serial) to measure
 * parallel efficiency (Speedup) across OpenMP, CUDA, and MPI implementations.
 *
 * Strictly enforces a 3-Tier Fine-Grained Profiling methodology:
 *   1. T_kernel: Sequential execution (RGB->YCbCr, 2D-DCT, Quantization).
 *   2. T_rle:    Sequential state-dependent Run-Length Encoding.
 *   3. T_comm:   Network/Bus overhead (Strictly 0.0s for local serial execution).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <algorithm> // Required for std::clamp
#include <cmath>     // Required for std::floor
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
 *       memory layout consistency and prevent ABI padding corruption during binary I/O.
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
 * @brief Loads image payload from disk and executes sequential color conversion.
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

    // Spatial truncation to prevent macroblock boundary faults during 8x8 DCT
    out_width = img_w - (img_w % 8);
    out_height = img_h - (img_h % 8);
    const int total_elements = out_width * out_height;

    out_Y.resize(total_elements);
    out_Cb.resize(total_elements);
    out_Cr.resize(total_elements);

    // [Compute Phase - Profiled] Pixel-wise Color Space Conversion (RGB -> YCbCr)
    auto t_start = std::chrono::high_resolution_clock::now();

    // Pure sequential mapping (No SIMD/Vectorization guarantees without compiler flags)
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            int src_idx = (y * img_w + x) * 3;
            int dest_idx = y * out_width + x;

            float R = data[src_idx];
            float G = data[src_idx + 1];
            float B = data[src_idx + 2];

            out_Y[dest_idx] = 0.299f * R + 0.587f * G + 0.114f * B;
            out_Cb[dest_idx] = -0.1687f * R - 0.3313f * G + 0.5f * B + 128.0f;
            out_Cr[dest_idx] = 0.5f * R - 0.4187f * G - 0.0813f * B + 128.0f;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    out_conversion_time = std::chrono::duration<double>(t_end - t_start).count();

    stbi_image_free(data); // Deallocate raw RGB host memory
    return true;
}

// =============================================================================
// Primary Orchestrator (Serial Execution)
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

    std::cout << "[HPC Pipeline] Booting Pure Serial Baseline Processing...\n";

    // --- Phase 1: Batch Workload Processing ---
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        const std::string filepath = entry.path().string();
        const std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;
        double conversion_time = 0.0;

        // Trigger Disk I/O and capture pure sequential compute time
        if (!load_image_from_file(filepath.c_str(), input_Y, input_Cb, input_Cr, width, height, conversion_time)) {
            std::cerr << "[ERROR] Artifact corruption or load failure detected in: " << filename << std::endl;
            continue;
        }

        // Failsafe boundary check post-truncation
        if (width <= 0 || height <= 0) {
            std::cerr << "[ERROR] Invalid dimensions post-truncation for: " << filename << std::endl;
            continue;
        }

        // --- Phase 2: Adaptive Quantization Matrix Formulation ---
        const int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
        float scaled_q_table_Y[64], scaled_q_table_C[64];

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

        std::vector<RLE_Token> bitstream_Y;
        std::vector<RLE_Token> bitstream_Cb;
        std::vector<RLE_Token> bitstream_Cr;

        // Reserve 50% spatial footprint heuristically to optimize push_back behavior
        bitstream_Y.reserve(total_elements / 2);
        bitstream_Cb.reserve(total_elements / 2);
        bitstream_Cr.reserve(total_elements / 2);

        // =====================================================================
        // 3-Tier Profiling Initialization
        // =====================================================================
        double time_kernel_s = conversion_time; // Pre-load T_kernel with sequential conversion time
        double time_rle_s = 0.0;
        double time_comm_s = 0.0; // Intrinsically zero for isolated serial processes

        // ---------------------------------------------------------------------
        // Tier 1 Execution: Compute Kernel (Sequential 2D-DCT & Quantization)
        // ---------------------------------------------------------------------
        auto t_start = std::chrono::high_resolution_clock::now();

        // Single-core execution acts as the undeniable unaccelerated physical limit
        for (int y = 0; y < height; y += 8) {
            for (int x = 0; x < width; x += 8) {
                forward_dct_quantize_block(input_Y, quantized_Y, scaled_q_table_Y, width, x, y);
                forward_dct_quantize_block(input_Cb, quantized_Cb, scaled_q_table_C, width, x, y);
                forward_dct_quantize_block(input_Cr, quantized_Cr, scaled_q_table_C, width, x, y);
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        time_kernel_s += std::chrono::duration<double>(t_end - t_start).count(); // Cumulate compute delta

        // ---------------------------------------------------------------------
        // Tier 2 Execution: Run-Length Encoding (Sequential Dependency)
        // ---------------------------------------------------------------------
        t_start = std::chrono::high_resolution_clock::now();

        encode_slice_rle(quantized_Y, bitstream_Y, 0, total_elements);
        encode_slice_rle(quantized_Cb, bitstream_Cb, 0, total_elements);
        encode_slice_rle(quantized_Cr, bitstream_Cr, 0, total_elements);

        t_end = std::chrono::high_resolution_clock::now();
        time_rle_s = std::chrono::duration<double>(t_end - t_start).count();

        // ---------------------------------------------------------------------
        // Phase 4: Telemetry Aggregation & Standard Out
        // ---------------------------------------------------------------------
        const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
        const long long total_tokens = bitstream_Y.size() + bitstream_Cb.size() + bitstream_Cr.size();

        // Ratio equation: (Original RGB Payload) / (Compressed Token Payload)
        const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);
        const double throughput_mps = megapixels / (total_pipeline_time > 0.0 ? total_pipeline_time : 1e-9);

        // Standardized CSV-compatible output for telemetry parsing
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
        const std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_serial.myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            // Write structural schema header
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            /// @brief Anonymous lambda to enforce contiguous binary writing per channel.
            auto write_channel = [&](const std::vector<RLE_Token>& stream) {
                int token_count = stream.size();
                out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                if (token_count > 0) {
                    out_file.write(reinterpret_cast<const char*>(stream.data()), token_count * sizeof(RLE_Token));
                }
                };

            // Order protocol must strictly match the de-serializer expectations
            write_channel(bitstream_Y);
            write_channel(bitstream_Cb);
            write_channel(bitstream_Cr);

            out_file.close();
        }
        else {
            std::cerr << "[FATAL] I/O Exception: Write permission denied for serialization target: " << out_filepath << std::endl;
        }
    }

    return 0; // Graceful termination
}