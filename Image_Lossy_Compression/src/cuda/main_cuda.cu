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

// External CUDA interface functions (linked via NVCC)
void copy_constants_to_gpu();
void run_dct_quantize_on_gpu(const std::vector<float>& h_input, std::vector<float>& h_output, const float* h_q_table, int width, int height);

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

    std::cout << "[HPC Pipeline] Booting CUDA Transition Pipeline (Color 3-Channel Route)..." << std::endl;

    // --- GPU Initialization ---
    // Select the primary CUDA device and load lookup tables into GPU Constant Memory
    CHECK_CUDA_ERROR(cudaSetDevice(0));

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
        // int quality_factor = 15;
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

        // ==========================================
        // Profiling Start: Parallel Compute Phase
        // ==========================================
        const auto start_time = std::chrono::high_resolution_clock::now();

        // Phase II & III: 2D-DCT and Quantization accelerated by CUDA
        // Data is dispatched to GPU VRAM, processed via SIMT architecture, and retrieved.
        run_dct_quantize_on_gpu(input_Y, quantized_Y, scaled_q_table_Y, width, height);
        run_dct_quantize_on_gpu(input_Cb, quantized_Cb, scaled_q_table_C, width, height);
        run_dct_quantize_on_gpu(input_Cr, quantized_Cr, scaled_q_table_C, width, height);

        // ==========================================
        // End Time Count
        // ==========================================
        auto end_time = std::chrono::high_resolution_clock::now();

        // Phase IV: Run-Length Encoding (RLE)
        // Executed sequentially on the CPU due to strong data dependencies preventing SIMT parallelization.
        encode_slice_rle(quantized_Y, bitstream_Y, 0, total_elements);
        encode_slice_rle(quantized_Cb, bitstream_Cb, 0, total_elements);
        encode_slice_rle(quantized_Cr, bitstream_Cr, 0, total_elements);

        // --- Metrics Calculation ---
        std::chrono::duration<double> diff = end_time - start_time;
        const long long total_tokens = bitstream_Y.size() + bitstream_Cb.size() + bitstream_Cr.size();
        const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);

        const double throughput_mps = megapixels / (diff.count() > 0.0 ? diff.count() : 1e-9);

        std::cout << "Processed: " << filename
            << " | CUDA Compute Time: " << diff.count() << " s"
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