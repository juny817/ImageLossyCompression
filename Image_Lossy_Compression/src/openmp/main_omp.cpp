#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <omp.h>
#include "utils.hpp"

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------

#pragma pack(push, 1)
/// @brief Standardized header for custom JPEG format.
/// @note Packed to 1 byte alignment to prevent cross-platform padding issues.
struct MyJpegHeader {
    int width;
    int height;
    int quality_scale;
};
#pragma pack(pop)

// Extern declarations for standard quantization tables (defined in utils.cpp)
extern const float STD_CHROMA_QUANT_TABLE[64];

// -----------------------------------------------------------------------------
// Main Execution
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    /*std::string input_dir = "../Image_Lossy_Compression/input_images";
    std::string output_dir = "../Image_Lossy_Compression/output_images";*/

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

    std::cout << "[HPC Pipeline] Booting OpenMP Batch Processing (Color 3-Channel Route)..." << std::endl;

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
        // int quality_factor = 15;
        int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);

        float scaled_q_table_Y[64];
        float scaled_q_table_C[64];

        // Generate independent quantization tables for Luma and Chroma components
        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;
        
        // --- Memory Allocation ---
        // Pre-allocate planar buffers to avoid reallocation overhead during computation
        std::vector<float> quantized_Y(total_elements, 0.0f);
        std::vector<float> quantized_Cb(total_elements, 0.0f);
        std::vector<float> quantized_Cr(total_elements, 0.0f);

        int max_threads = omp_get_max_threads();

        // Thread-local storage for RLE bitstreams to prevent write contention (Race Conditions)
        std::vector<std::vector<RLE_Token>> bitstreams_Y(max_threads);
        std::vector<std::vector<RLE_Token>> bitstreams_Cb(max_threads);
        std::vector<std::vector<RLE_Token>> bitstreams_Cr(max_threads);

        // ==========================================
        // Profiling Start: Parallel Compute Phase
        // ==========================================
        const double start_time = omp_get_wtime();

        // Phase II & III: 2D-DCT and Quantization
        // Schedule mapped dynamically to balance thread load across 8x8 macroblocks
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int y = 0; y < height; y += 8) {
            for (int x = 0; x < width; x += 8) {
                // Note that the chroma channel must be passed in scaled_q_table_C.
                forward_dct_quantize_block(input_Y, quantized_Y, scaled_q_table_Y, width, x, y);
                forward_dct_quantize_block(input_Cb, quantized_Cb, scaled_q_table_C, width, x, y);
                forward_dct_quantize_block(input_Cr, quantized_Cr, scaled_q_table_C, width, x, y);
            }
        }

        double end_time = omp_get_wtime();

        // Phase IV: Run-Length Encoding (RLE)
        // Coarse-grained parallelism: Domain decomposition by slicing the 1D buffer evenly
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int num_threads = omp_get_num_threads();

            const int chunk_size = total_elements / num_threads;
            const int start_idx = tid * chunk_size;
            // Ensure the last thread covers any remaining elements (modulo remainder)
            const int end_idx = (tid == num_threads - 1) ? total_elements : start_idx + chunk_size;

            encode_slice_rle(quantized_Y, bitstreams_Y[tid], start_idx, end_idx);
            encode_slice_rle(quantized_Cb, bitstreams_Cb[tid], start_idx, end_idx);
            encode_slice_rle(quantized_Cr, bitstreams_Cr[tid], start_idx, end_idx);
        }

        // ==========================================
        // Profiling End
        // ==========================================
        const double compute_time = end_time - start_time;

        // --- Metrics Calculation ---
        long long total_tokens = 0;
        for (int t = 0; t < max_threads; ++t) {
            total_tokens += bitstreams_Y[t].size() + bitstreams_Cb[t].size() + bitstreams_Cr[t].size();
        }

        double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);

        // Advanced HPC metric: Throughput (MP/s)
        const double throughput_mps = megapixels / (compute_time > 0.0 ? compute_time : 1e-9);

        std::cout << "Processed: " << filename
            << " | OpenMP Compute Time: " << compute_time << " s"
            << " | Throughput: " << throughput_mps << " MP/s"
            << " | Compression Ratio: " << compression_ratio << "x\n";

        // --- I/O Serialization (Binary Write) ---
        std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_omp" + ".myjpeg";
        std::ofstream out_file(out_filepath, std::ios::binary);

        if (out_file.is_open()) {
            MyJpegHeader header = { width, height, scale };
            out_file.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

            /// @brief Helper lambda to serialize thread-local bitstreams sequentially
            auto write_channel_bitstream = [&](const std::vector<std::vector<RLE_Token>>& channel_streams) {
                for (int t = 0; t < max_threads; ++t) {
                    int token_count = channel_streams[t].size();
                    out_file.write(reinterpret_cast<const char*>(&token_count), sizeof(int));
                    if (token_count > 0) {
                        out_file.write(reinterpret_cast<const char*>(channel_streams[t].data()),
                            token_count * sizeof(RLE_Token));
                    }
                }
                };

            // Order must strictly match the deserializer expectations in decoder.cpp (Y -> Cb -> Cr)
            write_channel_bitstream(bitstreams_Y);
            write_channel_bitstream(bitstreams_Cb);
            write_channel_bitstream(bitstreams_Cr);

            out_file.close();
        }
        else {
            std::cerr << "[FATAL] Write permission denied for: " << out_filepath << std::endl;
        }
    }

    return 0;
}