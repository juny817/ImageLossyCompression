#ifndef HPC_COMPRESSION_UTILS_HPP
#define HPC_COMPRESSION_UTILS_HPP

#include <vector>
#include <cmath>
#include <filesystem>
#include <cuda_runtime.h>


// =============================================================================
// Global Constants External Linkage Declarations
// =============================================================================

extern const float STD_QUANT_TABLE[64];
extern const float C_LUT[8];
extern const float COS_LUT[8][8];
extern const int ZIGZAG_ORDER[64];

extern const unsigned int STD_HUFFMAN_DC_CODES[12];
extern const int STD_HUFFMAN_DC_LENGTHS[12];
extern const unsigned int STD_HUFFMAN_AC_CODES[256];
extern const int STD_HUFFMAN_AC_LENGTHS[256];
extern const float STD_CHROMA_QUANT_TABLE[64];

// =============================================================================
// Core Data Structures
// =============================================================================

/// @brief Represents a Run-Length Encoded (RLE) token pair consisting of run length and quantized amplitude.
struct RLE_Token {
    int run_length;
    float value;
};

// =============================================================================
// Bitstream Utility Class
// =============================================================================

/// @brief Utility class for bit-level stream packing with compliance to JPEG byte-stuffing standards.
class BitWriter {
private:
    std::vector<unsigned char>& byte_buffer;
    unsigned int bit_buffer;
    int bit_count;

public:
    /// @brief Constructs a BitWriter bound to an output byte buffer.
    /// @reference buffer Target vector to store packed byte streams.
    BitWriter(std::vector<unsigned char>& buffer)
        : byte_buffer(buffer), bit_buffer(0), bit_count(0) {
    }

    /// @brief Writes a variable-length bit pattern to the stream.
    /// @param bits Value payload to write.
    /// @param length Number of bits to write from the payload.
    void write_bits(unsigned int bits, int length) {
        bit_buffer = (bit_buffer << length) | (bits & ((1 << length) - 1));
        bit_count += length;

        while (bit_count >= 8) {
            unsigned char byte_val = static_cast<unsigned char>((bit_buffer >> (bit_count - 8)) & 0xFF);
            byte_buffer.push_back(byte_val);
            
            // Enforce strict JPEG Byte Stuffing specification: stuff 0x00 after any 0xFF byte
            if (byte_val == 0xFF) {
                byte_buffer.push_back(0x00);
            }
            bit_count -= 8;
        }
    }

    /// @brief Flushes remaining bits in the buffer padded with ones to complete the final byte.
    void flush() {
        if (bit_count > 0) {
            write_bits((1 << (8 - bit_count)) - 1, 8 - bit_count);
        }
    }
};

// =============================================================================
// CUDA Error Handling Infrastructure
// =============================================================================

/// @brief Macro wrapper to automatically inspect CUDA API return codes with line/file telemetry.
#define CHECK_CUDA_ERROR(val) check((val), #val, __FILE__, __LINE__)

/// @brief Evaluates CUDA runtime errors and aborts execution if failures occur.
void check(cudaError_t err, const char* const func, const char* const file, const int line);

// =============================================================================
// Core Pipeline Function Prototypes
// =============================================================================

bool load_image_from_file(const char* filepath,
    std::vector<float>& out_Y,
    std::vector<float>& out_Cb,
    std::vector<float>& out_Cr,
    int& out_width, int& out_height);

int forward_dct_quantize_block(const std::vector<float>& input_image, std::vector<float>& quantized_buffer, const float* q_table, int width, int start_x, int start_y);

void inverse_idct_block(const std::vector<float>& quantized_buffer, std::vector<float>& reconstructed_buffer, const float* q_table, int width, int start_x, int start_y);

void encode_slice_rle(const std::vector<float>& quantized_buffer, std::vector<RLE_Token>& local_bitstream, int start_idx, int end_idx);

void get_vli(int value, unsigned int& vli_code, int& vli_size);

void encode_8x8_block_to_bitstream(const int* block, int& dc_pred, BitWriter& writer);

#endif // HPC_COMPRESSION_UTILS_HPP