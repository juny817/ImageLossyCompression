/**
 * @file main_mpi.cpp
 * @brief MPI-Accelerated Distributed Implementation of Lossy Image Compression.
 *
 * @details
 * Architectural paradigm: Single Program, Multiple Data (SPMD) over Distributed Memory.
 * Evaluates Inter-Process Communication (IPC) overhead against parallel compute gains.
 * Strictly enforces a 3-Tier Fine-Grained Profiling methodology:
 *   1. T_comm:   Network/IPC overhead (MPI_Bcast, MPI_Scatterv, MPI_Allgatherv, MPI_Reduce).
 *   2. T_kernel: Distributed compute phase (Linear RGB->YCbCr, Round-Robin 2D-DCT & Quantization).
 *   3. T_rle:    Rank 0 sequential bottleneck (Run-Length Encoding - State dependent).
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <algorithm> // Required for std::clamp
#include <cmath>     // Required for std::floor
#include <mpi.h>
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
// Primary Orchestrator (Distributed SMP Execution)
// =============================================================================

int main(int argc, char** argv) {
    // --- Phase 0: Distributed Environment Initialization ---
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid topology arguments.\n"
            << "Usage: mpiexec -n <ranks> " << argv[0] << " <input_dir> <output_dir> <quality>\n";
        return EXIT_FAILURE;
    }

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Unique identifier for current process
    MPI_Comm_size(MPI_COMM_WORLD, &size); // Total nodes/processes in the communicator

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
        if (rank == 0) std::cerr << "[FATAL] Invalid scalar constraint: " << argv[3] << "\n";
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // Rank 0 (Master) acts as the filesystem gatekeeper
    if (rank == 0) {
        if (!fs::exists(input_dir)) {
            std::cerr << "[FATAL] Input payload directory unreachable.\n";
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        if (!fs::exists(output_dir)) fs::create_directories(output_dir);

        std::cout << "[HPC Pipeline] Booting MPI Distributed Pipeline (Fully Decomposed IPC Architecture)...\n";
    }

    // --- Phase 1: Batch Workload Processing ---
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        const std::string filepath = entry.path().string();
        const std::string filename = entry.path().filename().string();

        // ---------------------------------------------------------------------
        // Telemetry Initialization (Zero-state alignment for accurate profiling)
        // ---------------------------------------------------------------------
        double time_kernel_s = 0.0;
        double time_rle_s = 0.0;
        double time_comm_s = 0.0;
        double t_start, t_end;

        int width = 0, height = 0, img_w = 0, img_h = 0, channels = 0;
        unsigned char* global_rgb = nullptr;

        // ---------------------------------------------------------------------
        // [I/O Phase] Strictly Serial Disk Read on Master Node (Rank 0)
        // ---------------------------------------------------------------------
        if (rank == 0) {
            global_rgb = stbi_load(filepath.c_str(), &img_w, &img_h, &channels, 3);
            if (global_rgb) {
                // Spatial truncation to prevent macroblock boundary faults
                width = img_w - (img_w % 8);
                height = img_h - (img_h % 8);
            }
            else {
                width = -1; // Fault signal for distributed cluster
            }
        }

        // --- Tier 3: Metadata Broadcast & Fault Tolerance ---
        // CRITICAL FIX: Synchronize failure states to prevent cluster deadlocks
        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        int dims[3] = { width, height, img_w };
        MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
        width = dims[0]; height = dims[1]; img_w = dims[2];

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // Safely bypass faulty artifacts across all distributed nodes globally
        if (width <= 0 || height <= 0) {
            if (rank == 0) {
                std::cerr << "[ERROR] Artifact corruption/load failure for: " << filename << "\n";
                if (global_rgb) stbi_image_free(global_rgb);
            }
            continue;
        }

        const int total_elements = width * height;
        const double megapixels = static_cast<double>(total_elements) / 1000000.0;

        // ---------------------------------------------------------------------
        // Phase 2: Domain Decomposition Matrix Setup
        // ---------------------------------------------------------------------
        // Implements 1D Linear Block Slicing for optimal Scatterv performance
        int chunk = total_elements / size;
        int rem = total_elements % size;

        std::vector<int> sendcounts(size, 0), displs(size, 0);       // Float (Y/Cb/Cr offsets)
        std::vector<int> rgb_sendcounts(size, 0), rgb_displs(size, 0); // Byte (RGB offsets)

        int current_disp = 0;
        int current_rgb_disp = 0;

        for (int i = 0; i < size; ++i) {
            sendcounts[i] = chunk + (i < rem ? 1 : 0);
            displs[i] = current_disp;
            current_disp += sendcounts[i];

            rgb_sendcounts[i] = sendcounts[i] * 3; // 3 Bytes per pixel stride
            rgb_displs[i] = current_rgb_disp;
            current_rgb_disp += rgb_sendcounts[i];
        }

        std::vector<unsigned char> local_rgb(rgb_sendcounts[rank]);

        // --- Tier 3: Scatterv Payload (Distribute Raw RGB Bytes) ---
        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        MPI_Scatterv(rank == 0 ? global_rgb : nullptr, rgb_sendcounts.data(), rgb_displs.data(), MPI_UNSIGNED_CHAR,
            local_rgb.data(), rgb_sendcounts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // Deallocate host RAM proactively to prevent memory exhaustion on Master Node
        if (rank == 0 && global_rgb) { stbi_image_free(global_rgb); }

        // ---------------------------------------------------------------------
        // Tier 1: Distributed Kernel Compute (RGB -> YCbCr Transformation)
        // ---------------------------------------------------------------------
        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        std::vector<float> local_Y(sendcounts[rank]);
        std::vector<float> local_Cb(sendcounts[rank]);
        std::vector<float> local_Cr(sendcounts[rank]);

        // Execute localized floating-point math strictly within assigned memory bounds
        for (int i = 0; i < sendcounts[rank]; ++i) {
            int rgb_idx = i * 3;
            float R = local_rgb[rgb_idx];
            float G = local_rgb[rgb_idx + 1];
            float B = local_rgb[rgb_idx + 2];

            local_Y[i] = 0.299f * R + 0.587f * G + 0.114f * B;
            local_Cb[i] = -0.1687f * R - 0.3313f * G + 0.5f * B + 128.0f;
            local_Cr[i] = 0.5f * R - 0.4187f * G - 0.0813f * B + 128.0f;
        }

        MPI_Barrier(MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        if (rank == 0) time_kernel_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 3: IPC Synchronization (Allgatherv for Spatial Integrity)
        // ---------------------------------------------------------------------
        // Crucial Architectual Note: Round-Robin 8x8 DCT relies on non-linear spatial matrices.
        // We must re-stitch the isolated YCbCr blocks into a global state across ALL nodes.
        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        std::vector<float> input_Y(total_elements);
        std::vector<float> input_Cb(total_elements);
        std::vector<float> input_Cr(total_elements);

        MPI_Allgatherv(local_Y.data(), sendcounts[rank], MPI_FLOAT, input_Y.data(), sendcounts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
        MPI_Allgatherv(local_Cb.data(), sendcounts[rank], MPI_FLOAT, input_Cb.data(), sendcounts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
        MPI_Allgatherv(local_Cr.data(), sendcounts[rank], MPI_FLOAT, input_Cr.data(), sendcounts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // --- Phase 3: Adaptive Quantization Matrix Formulation ---
        const int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
        float scaled_q_table_Y[64], scaled_q_table_C[64];

        for (int i = 0; i < 64; i++) {
            scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
            scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * scale + 50) / 100.0f), 1.0f, 255.0f);
        }

        std::vector<float> q_Y(total_elements, 0.0f), q_Cb(total_elements, 0.0f), q_Cr(total_elements, 0.0f);
        const int blocks_x = width / 8;
        const int blocks_y = height / 8;
        const int total_blocks = blocks_x * blocks_y;

        // ---------------------------------------------------------------------
        // Tier 1: Distributed Kernel Compute (2D-DCT & Quantization)
        // ---------------------------------------------------------------------
        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        // Round-robin scheduling inherently mitigates load imbalance caused by complex textures
        for (int b = rank; b < total_blocks; b += size) {
            int x = (b % blocks_x) * 8;
            int y = (b / blocks_x) * 8;
            forward_dct_quantize_block(input_Y, q_Y, scaled_q_table_Y, width, x, y);
            forward_dct_quantize_block(input_Cb, q_Cb, scaled_q_table_C, width, x, y);
            forward_dct_quantize_block(input_Cr, q_Cr, scaled_q_table_C, width, x, y);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        t_end = MPI_Wtime();
        if (rank == 0) time_kernel_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 3: Sparse Matrix Aggregation (MPI_Reduce Phase)
        // ---------------------------------------------------------------------
        std::vector<float> final_q_Y, final_q_Cb, final_q_Cr;
        if (rank == 0) {
            final_q_Y.resize(total_elements, 0.0f);
            final_q_Cb.resize(total_elements, 0.0f);
            final_q_Cr.resize(total_elements, 0.0f);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        // Safely collapse sparse disjoint matrices via arithmetic summation to Master Node
        MPI_Reduce(q_Y.data(), final_q_Y.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cb.data(), final_q_Cb.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(q_Cr.data(), final_q_Cr.data(), total_elements, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

        t_end = MPI_Wtime();
        if (rank == 0) time_comm_s += (t_end - t_start);

        // ---------------------------------------------------------------------
        // Tier 2: Run-Length Encoding (Master Node Sequential Bottleneck)
        // ---------------------------------------------------------------------
        // Amdahl's Law constraint: RLE exhibits state-dependency forbidding safe decomposition
        if (rank == 0) {
            std::vector<RLE_Token> bits_Y, bits_Cb, bits_Cr;

            t_start = MPI_Wtime();

            encode_slice_rle(final_q_Y, bits_Y, 0, total_elements);
            encode_slice_rle(final_q_Cb, bits_Cb, 0, total_elements);
            encode_slice_rle(final_q_Cr, bits_Cr, 0, total_elements);

            t_end = MPI_Wtime();
            time_rle_s += (t_end - t_start);

            // =================================================================
            // Phase 4: Telemetry Aggregation & Standard Out
            // =================================================================
            const long long total_tokens = bits_Y.size() + bits_Cb.size() + bits_Cr.size();
            const double compression_ratio = static_cast<double>(total_elements * 3) / (total_tokens > 0 ? total_tokens : 1);
            const double total_pipeline_time = time_kernel_s + time_rle_s + time_comm_s;
            const double throughput_mps = megapixels / (total_pipeline_time > 0.0 ? total_pipeline_time : 1e-9);

            std::cout << std::fixed << std::setprecision(6)
                << "Processed: " << filename
                << " | Kernel_s: " << time_kernel_s
                << " | RLE_s: " << time_rle_s
                << " | Comm_s: " << time_comm_s
                << " | Throughput: " << throughput_mps << " MP/s"
                << " | Compression Ratio: " << compression_ratio << "x\n";

            // =================================================================
            // Phase 5: Master Node I/O Serialization (Binary Write)
            // =================================================================
            const std::string out_filepath = output_dir + "/" + filename.substr(0, filename.find_last_of('.')) + "_mpi.myjpeg";
            std::ofstream out(out_filepath, std::ios::binary);

            if (out.is_open()) {
                MyJpegHeader header = { width, height, scale };
                out.write(reinterpret_cast<const char*>(&header), sizeof(MyJpegHeader));

                /// @brief Anonymous lambda to enforce contiguous binary writing per channel.
                auto write_bits = [&](const std::vector<RLE_Token>& b) {
                    int sz = b.size();
                    out.write(reinterpret_cast<const char*>(&sz), sizeof(int));
                    if (sz > 0) out.write(reinterpret_cast<const char*>(b.data()), sz * sizeof(RLE_Token));
                    };

                // Order protocol must strictly match decoder expectations
                write_bits(bits_Y); write_bits(bits_Cb); write_bits(bits_Cr);
                out.close();
            }
            else {
                std::cerr << "[FATAL] I/O Exception: Write permission denied for: " << out_filepath << "\n";
            }
        }
    }

    // Gracefully dissolve distributed infrastructure
    MPI_Finalize();
    return 0;
}