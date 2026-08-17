/**
 * @file main_serial.cpp
 * @brief Pure Serial Implementation of the HPC Lossy Image Compression Pipeline.
 *
 * Technical Details:
 * - Used strictly as the absolute Amdahl's Law baseline (T_serial).
 * - Implements strict 3-Tier Fine-Grained Profiling to align with parallel architectures:
 *   1. T_kernel: Time spent on sequential 2D-DCT and Quantization.
 *   2. T_rle: Time spent on sequential Run-Length Encoding.
 *   3. T_comm: Communication overhead (Strictly 0.0s for pure sequential local execution).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <chrono>
#include "utils.hpp"

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------

#pragma pack(push, 1)
struct MyJpegHeader {
    int width;
    int height;
    int quality_scale;
};
#pragma pack(pop)

extern const float STD_QUANT_TABLE[64];
extern const float STD_CHROMA_QUANT_TABLE[64];

// -----------------------------------------------------------------------------
// Main Execution
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid arguments.\n"
            << "Usage: " << argv[0] << " <input_dir> <output_dir> <quality_factor>\n";
        return EXIT_FAILURE;
    }

    std::string input_dir = argv[1];
    std::string output_dir = argv[2];
    int quality_factor = 0;

    try {
        quality_factor = std::stoi(argv[3]);
        if (quality_factor <= 0 || quality_factor > 100) {
            throw std::out_of_range("Must be between 1 and 100.");
        }
    }
    catch (const std::exception& e) {
        std::cerr << "[FATAL] Invalid quality_factor: " << argv[3] << "\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(input_dir)) {
        std::cerr << "[FATAL] Input directory missing.\n";
        return EXIT_FAILURE;
    }
    if (!fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    std::cout << "[HPC Pipeline] Booting Pure Serial Baseline Processing...\n";

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        const std::string filepath = entry.path().string();
        const std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;

        if (!load_image_from_file(filepath.c_str(), input_Y, input_Cb, input_Cr, width, height)) {
            continue;
        }

        const int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
        float scaled_q_table_Y[64], scaled_q_table_C[64];

        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        std::vector<float> quantized_Y(total_elements, 0.0f);
        std::vector<float> quantized_Cb(total_elements, 0.0f);
        std::vector<float> quantized_Cr(total_elements, 0.0f);

        std::vector<RLE_Token> bitstream_Y;
        std::vector<RLE_Token> bitstream_Cb;
        std::vector<RLE_Token> bitstream_Cr;

        // Pre-allocate to prevent dynamic reallocation overhead during profiling
        bitstream_Y.reserve(total_elements);
        bitstream_Cb.reserve(total_elements);
        bitstream_Cr.reserve(total_elements);

        // =====================================================================
        // 3-Tier Profiling Initialization
        // =====================================================================
        double time_kernel_s = 0.0;
        double time_rle_s = 0.0;
        double time_comm_s = 0.0; // Strictly zero for local serial execution

        // ---------------------------------------------------------------------
        // Tier 1: Kernel Execution (Sequential DCT & Quantization)
        // ---------------------------------------------------------------------
        auto t_start = std::chrono::high_resolution_clock::now();

        for (int y = 0; y < height; y += 8) {
            for (int x = 0; x < width; x += 8) {
                forward_dct_quantize_block(input_Y, quantized_Y, scaled_q_table_Y, width, x, y);
                forward_dct_quantize_block(input_Cb, quantized_Cb, scaled_q_table_C, width, x, y);
                forward_dct_quantize_block(input_Cr, quantized_Cr, scaled_q_table_C, width, x, y);
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        time_kernel_s = std::chrono::duration<double>(t_end - t_start).count();

        // ---------------------------------------------------------------------
        // Tier 2: Run-Length Encoding (Sequential Dependency)
        // ---------------------------------------------------------------------
        t_start = std::chrono::high_resolution_clock::now();

        encode_slice_rle(quantized_Y, bitstream_Y, 0, total_elements);
        encode_slice_rle(quantized_Cb, bitstream_Cb, 0, total_elements);
        encode_slice_rle(quantized_Cr, bitstream_Cr, 0, total_elements);

        t_end = std::chrono::high_resolution_clock::now();
        time_rle_s = std::chrono::duration<double>(t_end - t_start).count();

        // =====================================================================
        // Profiling End & Metrics Calculation
        // =====================================================================
        const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
        const long long total_tokens = bitstream_Y.size() + bitstream_Cb.size() + bitstream_Cr.size();
        const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);

        const double throughput_mps = megapixels / (total_pipeline_time > 0.0 ? total_pipeline_time : 1e-9);

        // OUTPUT MODIFICATION: Updated to expose 3-Tier Breakdown
        std::cout << std::fixed << std::setprecision(6)
            << "Processed: " << filename
            << " | Kernel_s: " << time_kernel_s
            << " | RLE_s: " << time_rle_s
            << " | Comm_s: " << time_comm_s
            << " | Throughput: " << throughput_mps << " MP/s"
            << " | Compression Ratio: " << compression_ratio << "x\n";

        // --- I/O Serialization (Binary Write) ---
        const std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_serial.myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            auto write_channel = [&](const std::vector<RLE_Token>& stream) {
                int token_count = stream.size();
                out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                if (token_count > 0) {
                    out_file.write(reinterpret_cast<const char*>(stream.data()), token_count * sizeof(RLE_Token));
                }
                };

            write_channel(bitstream_Y);
            write_channel(bitstream_Cb);
            write_channel(bitstream_Cr);

            out_file.close();
        }
    }

    return 0;
}