/**
 * @file utils.cpp
 * @brief Core image processing, 2D Discrete Cosine Transform (DCT), Quantization,
 *        and Entropy Coding routines for the HPC Lossy Compression pipeline.
 */

#include "utils.hpp"
#include <iostream>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

 // =============================================================================
 // Global Constants and Lookup Tables (Immutable Reference Data)
 // =============================================================================

/// @brief Standard JPEG Luminance Quantization Table (Annex K.1). Do not modify.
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

/// @brief Normalization factor lookup table for 1D/2D DCT basis functions.
const float C_LUT[8] = { 0.70710678118f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };

/// @brief Precomputed Cosine Lookup Table for accelerated 8x8 DCT/IDCT transformations.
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

/// @brief Standard JPEG Zig-Zag reordering index mapping for 8x8 blocks.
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

/// @brief Standard JPEG Chrominance Quantization Table (Annex K.1).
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

// =============================================================================
// Core Algorithm Implementations
// =============================================================================

/// @brief Loads an image from disk, forces 3-channel RGB decoding, and performs 
///        Color Space Conversion (CSC) from RGB to YCbCr using Rec. 601 standards.
bool load_image_from_file(const char* filepath,
    std::vector<float>& out_Y,
    std::vector<float>& out_Cb,
    std::vector<float>& out_Cr,
    int& out_width, int& out_height) {
    int img_w, img_h, channels;
    
    // Force loading into a 3-channel RGB interleaved buffer
    unsigned char* data = stbi_load(filepath, &img_w, &img_h, &channels, 3);
    if (!data) return false;

    // Truncate dimensions to be exact multiples of 8 to prevent macroblock boundary faults
    out_width = img_w - (img_w % 8);
    out_height = img_h - (img_h % 8);
    int total_elements = out_width * out_height;

    out_Y.resize(total_elements);
    out_Cb.resize(total_elements);
    out_Cr.resize(total_elements);

    // Pixel-wise Color Space Conversion: RGB to YCbCr (Rec. 601)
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
    stbi_image_free(data);
    return true;
}

/// @brief Performs Forward 2D Discrete Cosine Transform (DCT) and coefficient quantization 
///        on a single 8x8 macroblock.
int forward_dct_quantize_block(const std::vector<float>& input_image, std::vector<float>& quantized_buffer, const float* q_table, int width, int start_x, int start_y) {
    float local_block[8][8];
    float dct_block[8][8] = { 0.0f };
    int zero_count = 0;

    // Step 1: Extract 8x8 block and perform level shift (subtract 128 for centering)
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            local_block[y][x] = input_image[(start_y + y) * width + (start_x + x)] - 128.0f;
        }
    }

    // Step 2: Row-wise 1D DCT transformation using precomputed cosine lookups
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

    // Step 3: Column-wise 1D DCT transformation to complete the 2D DCT pipeline
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
            for (int y = 0; y < 8; ++y) {
                sum += temp_block[y][u] * COS_LUT[y][v];
            }
            dct_block[v][u] = 0.5f * C_LUT[v] * sum;
        }
    }

    // Step 4: Quantize coefficients using the provided quantization matrix and track zeros
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float quantized_val = std::round(dct_block[y][x] / q_table[y * 8 + x]);
            quantized_buffer[(start_y + y) * width + (start_x + x)] = quantized_val;
            if (quantized_val == 0.0f) zero_count++;
        }
    }
    return zero_count;
}

/// @brief Performs Inverse Quantization and Inverse 2D Discrete Cosine Transform (IDCT) 
///        to reconstruct spatial pixels from a quantized 8x8 block.
void inverse_idct_block(const std::vector<float>& quantized_buffer, std::vector<float>& reconstructed_buffer, const float* q_table, int width, int start_x, int start_y) {
    float dequantized_block[8][8];
    float temp_block[8][8] = { 0.0f };

    // Step 1: Dequantize coefficients back to frequency domain approximation
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            dequantized_block[y][x] = quantized_buffer[(start_y + y) * width + (start_x + x)] * q_table[y * 8 + x];
        }
    }

    // Step 2: Row-wise inverse transform synthesis
    for (int u = 0; u < 8; ++u) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += C_LUT[v] * dequantized_block[v][u] * COS_LUT[y][v];
            }
            temp_block[y][u] = 0.5f * sum;
        }
    }

    // Step 3: Column-wise inverse transform and final level shift restoration [0, 255]
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += C_LUT[u] * temp_block[y][u] * COS_LUT[x][u];
            }
            float pixel_val = 0.5f * sum + 128.0f;

            // Clamp pixel bounds to valid 8-bit image range
            pixel_val = std::clamp(pixel_val, 0.0f, 255.0f);
            reconstructed_buffer[(start_y + y) * width + (start_x + x)] = pixel_val;
        }
    }
}

/// @brief Encodes a designated 1D slice of quantized buffer using Run-Length Encoding (RLE).
void encode_slice_rle(const std::vector<float>& quantized_buffer, std::vector<RLE_Token>& local_bitstream, int start_idx, int end_idx) {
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

    // Flush trailing zero-runs at slice boundaries
    if (current_run > 0) {
        local_bitstream.push_back({ current_run, 0.0f });
    }
}

/// @brief Computes Variable Length Integer (VLI) representation for entropy encoding.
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

    if (value > 0) {
        vli_code = static_cast<unsigned int>(value);
    }
    else {
        vli_code = static_cast<unsigned int>(value - 1 + (1 << vli_size));
    }
}

/// @brief Encodes an 8x8 quantized frequency block into standardized Huffman bitstream tokens.
void encode_8x8_block_to_bitstream(const int* block, int& dc_pred, BitWriter& writer) {
    // Differential pulse code modulation (DPCM) encoding for DC coefficient
    int dc_val = block[0];
    int diff = dc_val - dc_pred;
    dc_pred = dc_val;

    unsigned int vli_code;
    int vli_size;
    get_vli(diff, vli_code, vli_size);

    writer.write_bits(STD_HUFFMAN_DC_CODES[vli_size], STD_HUFFMAN_DC_LENGTHS[vli_size]);
    writer.write_bits(vli_code, vli_size);

    // Sequential encoding for AC coefficients following zig-zag trajectory
    int run = 0;
    for (int i = 1; i < 64; ++i) {
        int val = block[ZIGZAG_ORDER[i]];

        if (val == 0) {
            run++;
        }
        else {
            // Handle runs exceeding 16 consecutive zeros using ZRL (Zero Run Length) symbols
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

    // Emit End-of-Block (EOB) marker if trailing coefficients are all zero
    if (run > 0) {
        writer.write_bits(STD_HUFFMAN_AC_CODES[0x00], STD_HUFFMAN_AC_LENGTHS[0x00]);
    }
}