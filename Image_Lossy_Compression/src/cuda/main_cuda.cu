/**
 * @file main_cuda.cpp
 * @brief CUDA-accelerated implementation of Lossy Image Compression.
 *
 * Technical Details:
 * - Leverages Heterogeneous computing (CPU + GPU).
 * - Implements 3-Tier Fine-Grained Profiling:
 *   1. T_kernel: Time spent on GPU SIMT for 2D-DCT and Quantization.
 *   2. T_rle: Time spent on CPU serial Run-Length Encoding (Branch-heavy).
 *   3. T_comm: Time spent on PCIe bus data transfers (Host<->Device).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <chrono> 
#include <iomanip>
#include "utils.hpp"

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------

#pragma pack(push, 1)
/// @brief Standardized header for custom JPEG format.
/// @note Packed to 1-byte alignment to prevent cross-platform padding issues.
struct MyJpegHeader {
    int width;
    int height;
    int quality_scale;
};
#pragma pack(pop)

// Extern declarations for standard quantization tables (defined in utils.cpp)
extern const float STD_QUANT_TABLE[64];
extern const float STD_CHROMA_QUANT_TABLE[64];

// =============================================================================
// External CUDA interface functions (linked via NVCC)
// Signature updated to capture T_kernel and T_comm via pass-by-reference.
// =============================================================================
void copy_constants_to_gpu();
void run_dct_quantize_on_gpu(const std::vector<float>& h_input,
    std::vector<float>& h_output,
    const float* h_q_table,
    int width, int height,
    double& out_time_kernel, // Maps to GPU Kernel Execution
    double& out_time_comm);  // Maps to PCIe Transfer Overhead

void run_rle_on_gpu(const std::vector<float>& h_quantized_data, std::vector<RLE_Token>& h_bitstream_out, double& out_time_rle, double& out_time_comm);

// -----------------------------------------------------------------------------
// Main Execution
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid arguments.\n"
            << "Usage: " << argv[0] << " <input_dir> <output_dir> <quality_factor>\n"
            << "Example: " << argv[0] << " ./input ./output 15\n";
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
        std::cerr << "[FATAL] Invalid quality_factor: " << argv[3] << " (" << e.what() << ")\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(input_dir)) {
        std::cerr << "[FATAL] Input directory does not exist: " << input_dir << "\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    std::cout << "[HPC Pipeline] Booting CUDA Heterogeneous Pipeline (PCIe-Bound Architecture)..." << std::endl;

    // --- GPU Initialization ---
    // Select the primary CUDA device and load lookup tables into GPU Constant Memory
    cudaSetDevice(0);
    copy_constants_to_gpu();

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        std::string filepath = entry.path().string();
        std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;

        if (!load_image_from_file(filepath.c_str(), input_Y, input_Cb, input_Cr, width, height)) {
            std::cerr << "[ERROR] Failed to load image: " << filename << std::endl;
            continue;
        }

        // --- Configuration & Quantization Setup ---
        int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);

        float scaled_q_table_Y[64];
        float scaled_q_table_C[64];

        /// @brief Generate independent quantization tables for Luma and Chroma components.
        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        // --- Memory Allocation ---
        std::vector<float> quantized_Y(total_elements, 0.0f);
        std::vector<float> quantized_Cb(total_elements, 0.0f);
        std::vector<float> quantized_Cr(total_elements, 0.0f);

        std::vector<RLE_Token> bitstream_Y;
        std::vector<RLE_Token> bitstream_Cb;
        std::vector<RLE_Token> bitstream_Cr;

        // Pre-allocate memory to avoid reallocation overhead during serial RLE execution
        bitstream_Y.reserve(total_elements / 2);
        bitstream_Cb.reserve(total_elements / 2);
        bitstream_Cr.reserve(total_elements / 2);

        // =====================================================================
        // 3-Tier Profiling Initialization
        // =====================================================================
        double time_kernel_s = 0.0; // T_kernel: GPU SIMT Execution
        double time_rle_s = 0.0; // T_rle: CPU Serial Execution
        double time_comm_s = 0.0; // T_comm: PCIe Data Transfer

        // ---------------------------------------------------------------------
        // Tier 1 & 3: Kernel Execution & PCIe Transfer
        // ---------------------------------------------------------------------
        // Data is dispatched to GPU VRAM, processed via SIMT architecture, and retrieved.
        // Telemetry is dynamically accumulated inside the wrapper function.
        run_dct_quantize_on_gpu(input_Y, quantized_Y, scaled_q_table_Y, width, height, time_kernel_s, time_comm_s);
        run_dct_quantize_on_gpu(input_Cb, quantized_Cb, scaled_q_table_C, width, height, time_kernel_s, time_comm_s);
        run_dct_quantize_on_gpu(input_Cr, quantized_Cr, scaled_q_table_C, width, height, time_kernel_s, time_comm_s);

        // ---------------------------------------------------------------------
        // Tier 2: Run-Length Encoding (Branch-Heavy CPU Fallback)
        // ---------------------------------------------------------------------
        // Executed sequentially on the CPU due to strong data dependencies preventing SIMT.
        auto rle_start = std::chrono::high_resolution_clock::now();

        encode_slice_rle(quantized_Y, bitstream_Y, 0, total_elements);
        encode_slice_rle(quantized_Cb, bitstream_Cb, 0, total_elements);
        encode_slice_rle(quantized_Cr, bitstream_Cr, 0, total_elements);

        auto rle_end = std::chrono::high_resolution_clock::now();
        time_rle_s = std::chrono::duration<double>(rle_end - rle_start).count();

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
        std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_cuda" + ".myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            /// @brief Helper lambda to serialize planar bitstreams sequentially
            auto write_channel_bitstream = [&](const std::vector<RLE_Token>& channel_stream) {
                int token_count = channel_stream.size();
                out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                if (token_count > 0) {
                    out_file.write(reinterpret_cast<const char*>(channel_stream.data()),
                        token_count * sizeof(RLE_Token));
                }
                };

            // Order must strictly match the de-serializer expectations in decoder.cpp (Y -> Cb -> Cr)
            write_channel_bitstream(bitstream_Y);
            write_channel_bitstream(bitstream_Cb);
            write_channel_bitstream(bitstream_Cr);

            out_file.close();
        }
        else {
            std::cerr << "[FATAL] Write permission denied for: " << out_filepath << std::endl;
        }
    }

    return 0;
}