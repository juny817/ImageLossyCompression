/**
 * @file main_mpi.cpp
 * @brief MPI-accelerated implementation of Lossy Image Compression.
 *
 * Technical Details:
 * - Leverages Distributed Memory architecture (Inter-Process Communication).
 * - Implements strict 3-Tier Fine-Grained Profiling:
 *   1. T_comm: Time spent on MPI_Bcast (payload distribution) & MPI_Reduce (aggregation).
 *   2. T_kernel: Time spent on local node SIMD/CPU execution of 2D-DCT and Quantization.
 *   3. T_rle: Time spent on Rank 0 sequential Run-Length Encoding.
 */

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
extern const float STD_QUANT_TABLE[64];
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
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // Rank 0 validates environment and handles directories
    if (rank == 0) {
        if (!fs::exists(input_dir)) {
            std::cerr << "[FATAL] Input directory does not exist: " << input_dir << "\n";
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        if (!fs::exists(output_dir)) {
            fs::create_directories(output_dir);
        }
        std::cout << "[HPC Pipeline] Booting MPI Distributed Pipeline (IPC-Bound Architecture)...\n";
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
                continue; // Skip faulty image
            }
        }

        // =====================================================================
        // 3-Tier Profiling Variables (Aggregated on Rank 0)
        // =====================================================================
        double time_kernel_s = 0.0;
        double time_rle_s = 0.0;
        double time_comm_s = 0.0;
        double t_start, t_end;

        // ---------------------------------------------------------------------
        // Tier 3: Communication (Data Distribution / Scatter Phase)
        // ---------------------------------------------------------------------
        // CRITICAL FIX: The previous implementation failed to capture Bcast overhead.
        MPI_Barrier(MPI_COMM_WORLD); // Synchronize before starting communication timer
        t_start = MPI_Wtime();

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

        // Broadcast the entire image payload to all nodes across the IPC bus
        MPI_Bcast(input_Y.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(input_Cb.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(input_Cr.data(), total_elements, MPI_FLOAT, 0, MPI_COMM_WORLD);

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // --- Configuration & Quantization Setup ---
        int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
        float scaled_q_table_Y[64], scaled_q_table_C[64];

        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        // Allocate thread-local output buffers initialized to 0
        std::vector<float> q_Y(total_elements, 0.0f), q_Cb(total_elements, 0.0f), q_Cr(total_elements, 0.0f);
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        const int blocks_x = width / 8;
        const int blocks_y = height / 8;
        const int total_blocks = blocks_x * blocks_y;

        // ---------------------------------------------------------------------
        // Tier 1: Kernel Execution (Distributed Computations)
        // ---------------------------------------------------------------------
        MPI_Barrier(MPI_COMM_WORLD); // Synchronize state to isolate Compute from Comm
        t_start = MPI_Wtime();

        // Round-robin distribution of 8x8 macroblocks across all MPI processes
        for (int b = rank; b < total_blocks; b += size) {
            int x = (b % blocks_x) * 8;
            int y = (b / blocks_x) * 8;
            forward_dct_quantize_block(input_Y, q_Y, scaled_q_table_Y, width, x, y);
            forward_dct_quantize_block(input_Cb, q_Cb, scaled_q_table_C, width, x, y);
            forward_dct_quantize_block(input_Cr, q_Cr, scaled_q_table_C, width, x, y);
        }

        // Synchronize state again to end Compute timer accurately before Gather phase
        MPI_Barrier(MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        if (rank == 0) time_kernel_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 3: Communication (Data Aggregation / Reduce Phase)
        // ---------------------------------------------------------------------
        std::vector<float> final_q_Y, final_q_Cb, final_q_Cr;
        if (rank == 0) {
            final_q_Y.resize(total_elements, 0.0f);
            final_q_Cb.resize(total_elements, 0.0f);
            final_q_Cr.resize(total_elements, 0.0f);
        }

        t_start = MPI_Wtime();

        /// @brief Safely aggregate distributed computations back to Rank 0.
        MPI_Reduce(q_Y.data(), final_q_Y.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cb.data(), final_q_Cb.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cr.data(), final_q_Cr.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 2: Run-Length Encoding (Rank 0 Bottleneck)
        // ---------------------------------------------------------------------
        if (rank == 0) {
            std::vector<RLE_Token> bits_Y, bits_Cb, bits_Cr;

            t_start = MPI_Wtime();

            // Phase IV: RLE - Executed sequentially due to distributed dependency
            encode_slice_rle(final_q_Y, bits_Y, 0, total_elements);
            encode_slice_rle(final_q_Cb, bits_Cb, 0, total_elements);
            encode_slice_rle(final_q_Cr, bits_Cr, 0, total_elements);

            t_end = MPI_Wtime();
            time_rle_s += (t_end - t_start);

            // =================================================================
            // Profiling End & Metrics Calculation (Rank 0 Only)
            // =================================================================
            const long long total_tokens = bits_Y.size() + bits_Cb.size() + bits_Cr.size();
            const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);

            const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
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

                // Order must strictly match the deserializer expectations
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

    // Terminate MPI execution environment gracefully
    MPI_Finalize();
    return 0;
}