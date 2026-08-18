/**
 * @file main_cuda.cu
 * @brief CUDA-Accelerated Heterogeneous Implementation of Lossy Image Compression.
 *
 * @details
 * Architectural paradigm: Host-directed, Device-executed (CPU orchestrates, GPU computes).
 * Strictly enforces a 3-Tier Fine-Grained Profiling methodology to isolate structural bottlenecks:
 *   1. T_kernel: Device-side SIMT execution time (RGB->YCbCr, 2D-DCT, Quantization).
 *   2. T_rle:    Host-side sequential execution time (Run-Length Encoding - Branch-heavy).
 *   3. T_comm:   Interconnect overhead (PCIe Host-to-Device & Device-to-Host transfers).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <chrono> 
#include <iomanip>
#include <algorithm> // Required for std::clamp
#include <cmath>     // Required for std::floor
#include "utils.hpp"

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
// External CUDA Interface Declarations (Resolved via NVCC Linker)
// =============================================================================

/// @brief Initializes Device Constant Memory (__constant__) with fixed routing tables.
void copy_constants_to_gpu();

/// @brief Offloads spatial-to-frequency domain transformation to GPU SIMT cores.
void run_dct_quantize_on_gpu(const std::vector<float>& h_input,
    std::vector<float>& h_output,
    const float* h_q_table,
    int width, int height,
    double& out_time_kernel, // Accumulator for pure Device compute time
    double& out_time_comm);  // Accumulator for PCIe transfer latency

/// @brief Fused pipeline: Decodes I/O on Host, transfers payload via PCIe, and executes 
///        Embarrassingly Parallel Color Space Conversion on Device.
void load_image_and_convert_on_gpu(const char* filepath,
    std::vector<float>& out_Y,
    std::vector<float>& out_Cb,
    std::vector<float>& out_Cr,
    int& out_width, int& out_height,
    double& out_time_kernel,
    double& out_time_comm);

// =============================================================================
// Primary Orchestrator (Host Execution)
// =============================================================================

int main(int argc, char** argv) {
    // --- Phase 0: CLI Argument Parsing & Validation ---
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid topology arguments.\n"
            << "Usage: " << argv[0] << " <input_dir> <output_dir> <quality_factor>\n"
            << "Example: " << argv[0] << " ./workload_in ./workload_out 15\n";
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

    std::cout << "[HPC Pipeline] Booting CUDA Heterogeneous Pipeline (PCIe-Bound Architecture)..." << std::endl;

    // --- Phase 1: GPU Context Initialization ---
    // Acquire exclusive context lock on the primary Device (GPU 0)
    cudaSetDevice(0);
    copy_constants_to_gpu();

    // --- Phase 2: Batch Workload Processing ---
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        const std::string filepath = entry.path().string();
        const std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;

        // ---------------------------------------------------------------------
        // Telemetry Initialization (Zero-state alignment for accurate profiling)
        // ---------------------------------------------------------------------
        double time_kernel_s = 0.0;
        double time_rle_s = 0.0;
        double time_comm_s = 0.0;

        // Trigger Heterogeneous Image Loading & Color Matrix Multiplication
        load_image_and_convert_on_gpu(filepath.c_str(), input_Y, input_Cb, input_Cr,
            width, height, time_kernel_s, time_comm_s);

        if (width == 0 || height == 0) {
            std::cerr << "[ERROR] Artifact corruption or dimension fault detected in: " << filename << std::endl;
            continue;
        }

        // --- Phase 3: Adaptive Quantization Setup ---
        // Dynamically scale quantization limits based on the user-defined quality scalar
        const int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);

        float scaled_q_table_Y[64];
        float scaled_q_table_C[64];

        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        // --- Phase 4: Host Memory Pre-allocation ---
        // Pre-allocate planar buffers to eliminate dynamic memory resizing overhead during execution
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

        // ---------------------------------------------------------------------
        // Tier 1 & 3 Execution: Compute-Intensive Kernel & PCIe Interconnect
        // ---------------------------------------------------------------------
        // Dispatches the planar channels sequentially to the GPU via PCIe bus,
        // performs SIMT DCT/Quantization, and retrieves the results back to Host RAM.
        run_dct_quantize_on_gpu(input_Y, quantized_Y, scaled_q_table_Y, width, height, time_kernel_s, time_comm_s);
        run_dct_quantize_on_gpu(input_Cb, quantized_Cb, scaled_q_table_C, width, height, time_kernel_s, time_comm_s);
        run_dct_quantize_on_gpu(input_Cr, quantized_Cr, scaled_q_table_C, width, height, time_kernel_s, time_comm_s);

        // ---------------------------------------------------------------------
        // Tier 2 Execution: CPU Sequential Fallback (State-Dependent Logic)
        // ---------------------------------------------------------------------
        // RLE exhibits strict serial data-dependencies that inherently map poorly to SIMT architecture.
        // Execution is relegated back to the Host CPU to prevent warp divergence.
        auto rle_start = std::chrono::high_resolution_clock::now();

        encode_slice_rle(quantized_Y, bitstream_Y, 0, total_elements);
        encode_slice_rle(quantized_Cb, bitstream_Cb, 0, total_elements);
        encode_slice_rle(quantized_Cr, bitstream_Cr, 0, total_elements);

        auto rle_end = std::chrono::high_resolution_clock::now();
        time_rle_s = std::chrono::duration<double>(rle_end - rle_start).count();

        // ---------------------------------------------------------------------
        // Phase 5: Telemetry Aggregation & Standard Out
        // ---------------------------------------------------------------------
        const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
        const long long total_tokens = bitstream_Y.size() + bitstream_Cb.size() + bitstream_Cr.size();

        // Ratio equation: (Original RGB Payload) / (Compressed Token Payload)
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
        // Phase 6: Host-Side I/O Serialization (Binary Write)
        // ---------------------------------------------------------------------
        std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_cuda.myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            // Write structural schema header
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            /// @brief Anonymous lambda to enforce contiguous binary writing per channel.
            auto write_channel_bitstream = [&](const std::vector<RLE_Token>& channel_stream) {
                int token_count = channel_stream.size();
                out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                if (token_count > 0) {
                    out_file.write(reinterpret_cast<const char*>(channel_stream.data()), token_count * sizeof(RLE_Token));
                }
                };

            // Order protocol must strictly match the de-serializer expectations (Y -> Cb -> Cr)
            write_channel_bitstream(bitstream_Y);
            write_channel_bitstream(bitstream_Cb);
            write_channel_bitstream(bitstream_Cr);

            out_file.close();
        }
        else {
            std::cerr << "[FATAL] I/O Exception: Write permission denied for serialization target: " << out_filepath << std::endl;
        }
    }

    return 0; // Graceful termination
}