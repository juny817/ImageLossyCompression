#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <mpi.h>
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
extern const float STD_CHROMA_QUANT_TABLE[64];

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

    // Initialize the MPI execution environment
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /*std::string input_dir = "../Image_Lossy_Compression/input_images";
    std::string output_dir = "../Image_Lossy_Compression/output_images";*/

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

    // Rank 0 is responsible for ensuring the output directory exists
    if (rank == 0 && !fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    if (rank == 0) {
        std::cout << "[HPC Pipeline] Booting MPI Distributed Pipeline (Split Profiling)...\n";
    }

    // --- Master Node (Rank 0): Directory Traversal & Task Orchestration ---
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        std::string filepath = entry.path().string();
        std::string filename = entry.path().filename().string();

        std::vector<float> input_Y, input_Cb, input_Cr;
        int width = 0, height = 0;

        // Rank 0 handles disk I/O to load the image
        if (rank == 0) {
            if (!load_image_from_file(filepath.c_str(), input_Y, input_Cb, input_Cr, width, height)) {
                std::cerr << "[ERROR] Failed to load image: " << filename << "\n";
                continue;
            }
        }

        // --- Global Synchronization & Broadcast ---
        // Broadcast image dimensions to all worker nodes to ensure spatial awareness
        int dims[2] = { width, height };
        MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
        width = dims[0]; height = dims[1];
        
        const int total_elements = width * height;

        // Worker nodes (Rank > 0) allocate memory to receive the broadcasted image
        if (rank != 0) {
            input_Y.resize(total_elements);
            input_Cb.resize(total_elements);
            input_Cr.resize(total_elements);
        }

        // Broadcast the entire image payload to all nodes. 
        // Highly efficient for images of moderate size (VRAM/RAM limit context).
        MPI_Bcast(input_Y.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(input_Cb.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(input_Cr.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);

        // --- Configuration & Quantization Setup ---
        // int quality_factor = 15;
        int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);

        float scaled_q_table_Y[64], scaled_q_table_C[64];

        /// @brief Generate independent quantization tables for Luma and Chroma components.
        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        // Allocate thread-local output buffers initialized to 0
        std::vector<float> q_Y(total_elements, 0.0f), q_Cb(total_elements, 0.0f), q_Cr(total_elements, 0.0f);

        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        // --- Domain Decomposition (Macroblock Level) ---
        const int blocks_x = width / 8;
        const int blocks_y = height / 8;
        const int total_blocks = blocks_x * blocks_y;

        // Wait for all processes to reach this point before starting the timer
        MPI_Barrier(MPI_COMM_WORLD);

        // ==========================================
        // Profiling Start: Parallel Compute Phase (MPI)
        // ==========================================
        const double start_time = MPI_Wtime();

        // Round-robin distribution of 8x8 macroblocks across all MPI processes
         // Ensures load balancing without complex domain mapping
        for (int b = rank; b < total_blocks; b += size) {
            int x = (b % blocks_x) * 8;
            int y = (b / blocks_x) * 8;
            forward_dct_quantize_block(input_Y, q_Y, scaled_q_table_Y, width, x, y);
            forward_dct_quantize_block(input_Cb, q_Cb, scaled_q_table_C, width, x, y);
            forward_dct_quantize_block(input_Cr, q_Cr, scaled_q_table_C, width, x, y);
        }

        // --- Reduction & Synchronization ---
        /// @brief Safely aggregate distributed macroblock computations back to Rank 0.
        /// Since blocks are spatially isolated (non-overlapping), MPI_SUM acts as a perfect merge.
        std::vector<float> final_q_Y(total_elements, 0.0f), final_q_Cb(total_elements, 0.0f), final_q_Cr(total_elements, 0.0f);

        MPI_Reduce(q_Y.data(), final_q_Y.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cb.data(), final_q_Cb.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cr.data(), final_q_Cr.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

        const double end_time = MPI_Wtime();
        const double diff = end_time - start_time;

        // --- Serial Compute Phase (Rank 0 Only) ---
        if (rank == 0) {
            std::vector<RLE_Token> bits_Y, bits_Cb, bits_Cr;

            // Phase IV: Run-Length Encoding (RLE) - Executed sequentially due to data dependency
            encode_slice_rle(final_q_Y, bits_Y, 0, total_elements);
            encode_slice_rle(final_q_Cb, bits_Cb, 0, total_elements);
            encode_slice_rle(final_q_Cr, bits_Cr, 0, total_elements);

            // --- Metrics Calculation ---
            const long long total_tokens = bits_Y.size() + bits_Cb.size() + bits_Cr.size();
            const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);

            const double throughput_mps = megapixels / (diff > 0.0 ? diff : 1e-9);

            // Output professional micro-benchmarking breakdown
            std::cout << "Processed: " << filename
                << " | MPI Compute Time: " << diff << " s"
                << " | Throughput: " << throughput_mps << " MP/s"
                << " | Compression Ratio: " << compression_ratio << "x\n";

            // --- I/O Serialization (Binary Write) ---
            const std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_mpi.myjpeg";
            std::ofstream out(out_filepath, std::ios::binary);

            if (out.is_open()) {
                MyJpegHeader header = { width, height, scale };
                out.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

                /// @brief Helper lambda to serialize planar bitstreams sequentially
                auto write_bits = [&](const std::vector<RLE_Token>& b) {
                    int sz = b.size();
                    out.write(reinterpret_cast<const char*>(&sz), sizeof(int));
                    if (sz > 0) {
                        out.write(reinterpret_cast<const char*>(b.data()), sz * sizeof(RLE_Token));
                    }
                    };

                // Order must strictly match the deserializer expectations in decoder.cpp (Y -> Cb -> Cr)
                write_bits(bits_Y);
                write_bits(bits_Cb);
                write_bits(bits_Cr);

                out.close();
            }
            else {
                std::cerr << "[FATAL] Write permission denied for: " << out_filepath << "\n";
            }
        }
    }

    // Terminate MPI execution environment
    MPI_Finalize();
    return 0;
}