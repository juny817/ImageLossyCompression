/**
 * @file utils.cpp
 * @brief Core arithmetic and algorithmic subroutines for the HPC Lossy Compression pipeline.
 *
 * @details
 * Encapsulates highly optimized implementations of the 2D Discrete Cosine Transform (DCT),
 * Quantization, Inverse IDCT, and Entropy Coding (RLE & Huffman).
 * Designed as a stateless, thread-safe library to safely serve both sequential (Serial)
 * and concurrent (OpenMP, CUDA, MPI) execution topologies.
 */

#include "utils.hpp"
#include <iostream>
#include <cmath>     // Required for std::round, std::abs
#include <algorithm> // Required for std::clamp

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

 // =============================================================================
 // Global Constants and Immutable Lookup Tables (LUTs)
 // =============================================================================

 /**
  * @brief Standard JPEG Luminance (Luma) Quantization Matrix.
  * @note Derived from ITU-T T.81 (Annex K.1). Represents the baseline perceptual
  *       thresholds for human vision sensitivity to spatial frequencies.
  */
const float STD_QUANT_TABLE[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
};

/**
 * @brief Standard JPEG Chrominance (Chroma) Quantization Matrix.
 * @note Imposes significantly harsher quantization on color channels, exploiting
 *       the human eye's lower sensitivity to high-frequency color variations.
 */
const float STD_CHROMA_QUANT_TABLE[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

/**
 * @brief Orthogonal normalization factors for 1D/2D DCT basis functions.
 * @details C(u) = 1/sqrt(2) for u=0, and 1.0 for u>0.
 */
const float C_LUT[8] = { 0.70710678118f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };

/**
 * @brief Precomputed Cosine Basis Lookup Table for 8x8 spatial-frequency conversions.
 * @details Drastically eliminates transcendental trigonometric ALU overhead during
 *          tight inner-loop matrix multiplications.
 */
const float COS_LUT[8][8] = {
    { 1.00000f,  0.98079f,  0.92388f,  0.83147f,  0.70711f,  0.55557f,  0.38268f,  0.19509f },
    { 1.00000f,  0.83147f,  0.38268f, -0.19509f, -0.70711f, -0.98079f, -0.92388f, -0.55557f },
    { 1.00000f,  0.55557f, -0.38268f, -0.98079f, -0.70711f,  0.19509f,  0.92388f,  0.83147f },
    { 1.00000f,  0.19509f, -0.92388f, -0.55557f,  0.70711f,  0.83147f, -0.38268f, -0.98079f },
    { 1.00000f, -0.19509f, -0.92388f,  0.55557f,  0.70711f, -0.83147f, -0.38268f,  0.98079f },
    { 1.00000f, -0.55557f, -0.38268f,  0.98079f, -0.70711f, -0.19509f,  0.92388f, -0.83147f },
    { 1.00000f, -0.83147f,  0.38268f,  0.19509f, -0.70711f,  0.98079f, -0.92388f,  0.55557f },
    { 1.00000f, -0.98079f,  0.92388f, -0.83147f,  0.70711f, -0.55557f,  0.38268f, -0.19509f }
};

/**
 * @brief Standard JPEG Zig-Zag traversal index map.
 * @details Reorders the 8x8 DCT coefficients into a 1D array to maximize
 *          contiguous sequences of high-frequency zeros for optimal RLE compression.
 */
const int ZIGZAG_ORDER[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 57, 56, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

// --- Huffman Encoding Primitive Tables ---
const unsigned int STD_HUFFMAN_DC_CODES[12] = {
    0x00, 0x02, 0x03, 0x03, 0x04, 0x05, 0x06, 0x0E, 0x1E, 0x3E, 0x7E, 0xFE
};
const int STD_HUFFMAN_DC_LENGTHS[12] = {
    2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9
};

const unsigned int STD_HUFFMAN_AC_CODES[256] = {
    0x0A, 0x00, 0x01, 0x04, 0x0B, 0x1A, 0x78, 0xF8, 0x3F6, 0xFF82, 0xFF83, 0, 0, 0, 0, 0,
    0x00, 0x02, 0x0C, 0x1B, 0x79, 0x1F6, 0x7F6, 0xFF84, 0xFF85, 0xFF86, 0xFF87, 0, 0, 0, 0, 0,
    0x00, 0x03, 0x1C, 0x3A, 0xF9, 0x3F7, 0xFF88, 0xFF89, 0xFF8A, 0xFF8B, 0xFF8C, 0, 0, 0, 0, 0,
    0x00, 0x04, 0x3B, 0x7A, 0x1F7, 0x7F7, 0xFF8D, 0xFF8E, 0xFF8F, 0xFF90, 0xFF91, 0, 0, 0, 0, 0,
    0x00, 0x05, 0x3C, 0xFA, 0x3F8, 0xFF92, 0xFF93, 0xFF94, 0xFF95, 0xFF96, 0xFF97, 0, 0, 0, 0, 0,
    0x00, 0x06, 0x3D, 0xFB, 0x3F9, 0xFF98, 0xFF99, 0xFF9A, 0xFF9B, 0xFF9C, 0xFF9D, 0, 0, 0, 0, 0,
    0x00, 0x07, 0x7B, 0x1F8, 0x7F8, 0xFF9E, 0xFF9F, 0xFFA0, 0xFFA1, 0xFFA2, 0xFFA3, 0, 0, 0, 0, 0,
    0x00, 0x08, 0x7C, 0x1F9, 0x7F9, 0xFFA4, 0xFFA5, 0xFFA6, 0xFFA7, 0xFFA8, 0xFFA9, 0, 0, 0, 0, 0,
    0x00, 0x09, 0x7D, 0x3FA, 0xFF80, 0xFFAA, 0xFFAB, 0xFFAC, 0xFFAD, 0xFFAE, 0xFFAF, 0, 0, 0, 0, 0,
    0x00, 0x0A, 0x7E, 0x3FB, 0xFF81, 0xFFB0, 0xFFB1, 0xFFB2, 0xFFB3, 0xFFB4, 0xFFB5, 0, 0, 0, 0, 0,
    0x00, 0x0B, 0x7F, 0x3FC, 0xFFB6, 0xFFB7, 0xFFB8, 0xFFB9, 0xFFBA, 0xFFBB, 0xFFBC, 0, 0, 0, 0, 0,
    0x00, 0x0D, 0x1FA, 0x3FD, 0xFFBD, 0xFFBE, 0xFFBF, 0xFFC0, 0xFFC1, 0xFFC2, 0xFFC3, 0, 0, 0, 0, 0,
    0x00, 0x0E, 0x1FB, 0x3FE, 0xFFC4, 0xFFC5, 0xFFC6, 0xFFC7, 0xFFC8, 0xFFC9, 0xFFCA, 0, 0, 0, 0, 0,
    0x00, 0x0F, 0x1FC, 0x7FA, 0xFFCB, 0xFFCC, 0xFFCD, 0xFFCE, 0xFFCF, 0xFFD0, 0xFFD1, 0, 0, 0, 0, 0,
    0x00, 0x18, 0x1FD, 0x7FB, 0xFFD2, 0xFFD3, 0xFFD4, 0xFFD5, 0xFFD6, 0xFFD7, 0xFFD8, 0, 0, 0, 0, 0,
    0x01, 0x19, 0x1FE, 0x7FC, 0xFFD9, 0xFFDA, 0xFFDB, 0xFFDC, 0xFFDD, 0xFFDE, 0xFFDF, 0, 0, 0, 0, 0
};
const int STD_HUFFMAN_AC_LENGTHS[256] = {
    4, 0, 2, 3, 4, 5, 7, 8, 10, 16, 16, 0, 0, 0, 0, 0,
    0, 2, 4, 5, 7, 9, 11, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 3, 5, 6, 8, 10, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 4, 6, 7, 9, 11, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 5, 7, 8, 10, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 5, 7, 8, 10, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 6, 7, 9, 11, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 6, 8, 9, 11, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 6, 8, 10, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 7, 8, 10, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 7, 9, 10, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 8, 9, 10, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 8, 9, 10, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 9, 9, 11, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    0, 9, 10, 11, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0,
    11, 10, 10, 11, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0
};

// =============================================================================
// Core Algorithm Implementations
// =============================================================================

/**
 * @brief Executes Forward 2D Discrete Cosine Transform (DCT) and static Quantization
 *        on a specific 8x8 macroblock within the global spatial plane.
 *
 * @param input_image 1D continuous array representing the global spatial image plane.
 * @param quantized_buffer Destination buffer for the transformed frequency coefficients.
 * @param q_table Scaled quantization matrix specific to the current plane (Luma/Chroma).
 * @param width Global spatial width stride.
 * @param start_x Macroblock anchor X-coordinate.
 * @param start_y Macroblock anchor Y-coordinate.
 * @return Total count of zeroed AC/DC coefficients post-quantization (used for entropy profiling).
 */
int forward_dct_quantize_block(const std::vector<float>& input_image, std::vector<float>& quantized_buffer, const float* q_table, int width, int start_x, int start_y) {
    float local_block[8][8];
    float dct_block[8][8] = { 0.0f };
    int zero_count = 0;

    // --- Step 1: Spatial Extraction & DC Level Shifting ---
    // Translates the unsigned integer range [0, 255] into a symmetric spectrum [-128, 127]
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            local_block[y][x] = input_image[(start_y + y) * width + (start_x + x)] - 128.0f;
        }
    }

    // --- Step 2: Row-wise 1D DCT Transformation ---
    // Exploits matrix separability to reduce complexity from O(N^4) to O(N^3)
    float temp_block[8][8] = { 0.0f };
    for (int y = 0; y < 8; ++y) {
        for (int u = 0; u < 8; ++u) {
            float sum = 0.0f;
            for (int x = 0; x < 8; ++x) {
                sum += local_block[y][x] * COS_LUT[x][u];
            }
            temp_block[y][u] = 0.5f * C_LUT[u] * sum;
        }
    }

    // --- Step 3: Column-wise 1D DCT Synthesis ---
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
            for (int y = 0; y < 8; ++y) {
                sum += temp_block[y][u] * COS_LUT[y][v];
            }
            dct_block[v][u] = 0.5f * C_LUT[v] * sum;
        }
    }

    // --- Step 4: Lossy Frequency Quantization ---
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            // Apply aggressive scalar division and rounding to truncate high-frequency fidelity
            float quantized_val = std::round(dct_block[y][x] / q_table[y * 8 + x]);
            quantized_buffer[(start_y + y) * width + (start_x + x)] = quantized_val;

            if (quantized_val == 0.0f) {
                zero_count++;
            }
        }
    }
    return zero_count;
}

/**
 * @brief Performs Inverse Quantization and Inverse 2D-DCT (IDCT) to reconstruct
 *        the spatial pixel domain from encoded frequency coefficients.
 *
 * @param quantized_buffer Source 1D buffer containing frequency coefficients.
 * @param reconstructed_buffer Destination spatial domain matrix.
 * @param q_table Scaled quantization matrix used during the forward encoding pass.
 * @param width Global spatial width stride.
 * @param start_x Macroblock anchor X-coordinate.
 * @param start_y Macroblock anchor Y-coordinate.
 */
void inverse_idct_block(const std::vector<float>& quantized_buffer, std::vector<float>& reconstructed_buffer, const float* q_table, int width, int start_x, int start_y) {
    float dequantized_block[8][8];
    float temp_block[8][8] = { 0.0f };

    // --- Step 1: Inverse Frequency Dequantization ---
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            dequantized_block[y][x] = quantized_buffer[(start_y + y) * width + (start_x + x)] * q_table[y * 8 + x];
        }
    }

    // --- Step 2: Row-wise 1D Inverse Synthesis ---
    for (int u = 0; u < 8; ++u) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += C_LUT[v] * dequantized_block[v][u] * COS_LUT[y][v];
            }
            temp_block[y][u] = 0.5f * sum;
        }
    }

    // --- Step 3: Column-wise IDCT and Level Shift Restoration ---
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += C_LUT[u] * temp_block[y][u] * COS_LUT[x][u];
            }
            // Restore DC level shifting (+128)
            float pixel_val = 0.5f * sum + 128.0f;

            // Clamping forces the floating-point anomalies back into strict 8-bit [0, 255] bounds
            pixel_val = std::clamp(pixel_val, 0.0f, 255.0f);
            reconstructed_buffer[(start_y + y) * width + (start_x + x)] = pixel_val;
        }
    }
}

/**
 * @brief Executes stateless Run-Length Encoding (RLE) on an isolated 1D frequency slice.
 *
 * @param quantized_buffer Contiguous matrix of 2D-DCT coefficients.
 * @param local_bitstream Thread-local structure to accumulate variable-length zero runs.
 * @param start_idx Thread execution domain boundary (inclusive).
 * @param end_idx Thread execution domain boundary (exclusive).
 */
void encode_slice_rle(const std::vector<float>& quantized_buffer, std::vector<RLE_Token>& local_bitstream, int start_idx, int end_idx) {
    // Heuristic reserve to mitigate catastrophic std::vector reallocation stalls
    local_bitstream.reserve((end_idx - start_idx) / 4);
    int current_run = 0;

    for (int i = start_idx; i < end_idx; ++i) {
        float val = quantized_buffer[i];
        if (val == 0.0f) {
            current_run++;
        }
        else {
            local_bitstream.push_back({ current_run, val });
            current_run = 0;
        }
    }

    // Guarantee that boundary trailing zeros are securely flushed into the stream
    if (current_run > 0) {
        local_bitstream.push_back({ current_run, 0.0f });
    }
}

/**
 * @brief Translates an integer coefficient into Variable Length Integer (VLI) protocol bits.
 *
 * @param value Raw frequency differential/coefficient.
 * @param vli_code Output bitwise integer holding the VLI payload.
 * @param vli_size Total active bit-width occupied by the code.
 */
void get_vli(int value, unsigned int& vli_code, int& vli_size) {
    if (value == 0) {
        vli_size = 0;
        vli_code = 0;
        return;
    }

    int abs_val = std::abs(value);
    vli_size = 0;
    while (abs_val > 0) {
        vli_size++;
        abs_val >>= 1;
    }

    // Map negative magnitude bits using ones' complement paradigm mapping
    if (value > 0) {
        vli_code = static_cast<unsigned int>(value);
    }
    else {
        vli_code = static_cast<unsigned int>(value - 1 + (1 << vli_size));
    }
}

/**
 * @brief Transmutes an 8x8 AC/DC block into optimized Huffman encoding payloads.
 *
 * @param block Local memory array populated with zig-zag reordered block data.
 * @param dc_pred Reference holding the sequential state logic for Delta PCM encoding.
 * @param writer Stream orchestrator mutating logical payloads into byte-aligned disk formats.
 */
void encode_8x8_block_to_bitstream(const int* block, int& dc_pred, BitWriter& writer) {
    // --- Phase 1: Differential Pulse Code Modulation (DPCM) for DC ---
    int dc_val = block[0];
    int diff = dc_val - dc_pred;
    dc_pred = dc_val; // State mutation for the next sequence evaluation

    unsigned int vli_code;
    int vli_size;
    get_vli(diff, vli_code, vli_size);

    writer.write_bits(STD_HUFFMAN_DC_CODES[vli_size], STD_HUFFMAN_DC_LENGTHS[vli_size]);
    writer.write_bits(vli_code, vli_size);

    // --- Phase 2: Sequential RLE/Huffman Fusion for AC Coefficients ---
    int run = 0;
    for (int i = 1; i < 64; ++i) {
        int val = block[ZIGZAG_ORDER[i]];

        if (val == 0) {
            run++;
        }
        else {
            // Mitigate Zero Run Length (ZRL) bounds by injecting standard 0xF0 markers
            while (run >= 16) {
                writer.write_bits(STD_HUFFMAN_AC_CODES[0xF0], STD_HUFFMAN_AC_LENGTHS[0xF0]);
                run -= 16;
            }
            get_vli(val, vli_code, vli_size);
            int ac_idx = (run << 4) | vli_size;
            writer.write_bits(STD_HUFFMAN_AC_CODES[ac_idx], STD_HUFFMAN_AC_LENGTHS[ac_idx]);
            writer.write_bits(vli_code, vli_size);
            run = 0;
        }
    }

    // Emit standard End-of-Block (EOB) terminator to truncate high-frequency zero tails
    if (run > 0) {
        writer.write_bits(STD_HUFFMAN_AC_CODES[0x00], STD_HUFFMAN_AC_LENGTHS[0x00]);
    }
}