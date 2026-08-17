/**
 * @file decoder.cpp
 * @brief Universal Image Decoder and Quantitative Evaluation Pipeline (Phase V)
 *        for decompressing .myjpeg files, executing IDCT, and computing fidelity metrics.
 */

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include "utils.hpp"
#include "metrics.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------

#pragma pack(push, 1)
/// @brief Standardized header for custom JPEG format.
struct MyJpegHeader {
    int width;
    int height;
    int quality_scale;
};
#pragma pack(pop)

// Extern declaration for standard chrominance quantization table (defined in utils.cpp)
extern const float STD_CHROMA_QUANT_TABLE[64];

// -----------------------------------------------------------------------------
// Decoder Subroutines
// -----------------------------------------------------------------------------

/// @brief Decodes a single planar channel's RLE bitstream back into a quantized frequency buffer.
/// @param in_file Input file stream positioned at the channel token block.
/// @param reconstructed_quantized Destination buffer to populate with de-serialized coefficients.
/// @param total_elements Total number of pixels/coefficients in the target plane.
/// @return True on successful parsing.
bool decode_channel_rle(std::ifstream& in_file, std::vector<float>& reconstructed_quantized, int total_elements) {
    int current_global_idx = 0;

    while (in_file.peek() != EOF && current_global_idx < total_elements) {
        int token_count = 0;
        in_file.read(reinterpret_cast<char*>(&token_count), sizeof(int));

        if (token_count > 0) {
            std::vector<RLE_Token> local_tokens(token_count);
            in_file.read(reinterpret_cast<char*>(local_tokens.data()), token_count * sizeof(RLE_Token));

            for (const auto& token : local_tokens) {
                current_global_idx += token.run_length;
                if (token.value != 0.0f && current_global_idx < total_elements) {
                    reconstructed_quantized[current_global_idx] = token.value;
                    current_global_idx++;
                }
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Main Execution
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "[FATAL] Invalid arguments.\n"
            << "Usage: " << argv[0] << " <original_dir> <compressed_dir> <output_dir>\n"
            << "Example: " << argv[0] << " ../input_images ../output_images ../validation_images\n";
        return EXIT_FAILURE;
    }

    /*std::string original_dir = "../Image_Lossy_Compression/input_images";
    std::string compressed_dir = "../Image_Lossy_Compression/output_images";
    std::string output_dir = "../Image_Lossy_Compression/validation_images";*/

    const std::string original_dir = argv[1];
    const std::string compressed_dir = argv[2];
    const std::string output_dir = argv[3];

    if (!fs::exists(original_dir)) {
        std::cerr << "[FATAL] Original directory does not exist: " << original_dir << "\n";
        return EXIT_FAILURE;
    }
    if (!fs::exists(compressed_dir)) {
        std::cerr << "[FATAL] Compressed directory does not exist: " << compressed_dir << "\n";
        return EXIT_FAILURE;
    }

    if (!fs::exists(output_dir)) fs::create_directories(output_dir);

    std::cout << "[Phase V] Booting Universal Image Decoder & Quantitative Evaluation Pipeline..." << std::endl;

    for (const auto& entry : fs::directory_iterator(original_dir)) {
        if (!entry.is_regular_file()) continue;

        std::string orig_filepath = entry.path().string();
        std::string filename = entry.path().filename().string();
        std::string pure_name = filename.substr(0, filename.find_last_of('.'));

        // Lazy-loading state tracking for reference source images
        bool orig_loaded = false;
        std::vector<float> orig_Y, orig_Cb, orig_Cr;
        int width = 0, height = 0;

        // Candidate suffixes mapping different parallel architectures and baseline routes
        std::vector<std::string> suffixes = { "_serial", "_omp", "_cuda", "_mpi", "" };

        // Iterate through all candidate compressed variants for the current source image
        for (const auto& suffix : suffixes) {
            std::string matched_comp_name = pure_name + suffix; // e.g. kodim03_omp
            std::string comp_filepath = compressed_dir + "/" + matched_comp_name + ".myjpeg";

            // Skip if the specific architecture artifact does not exist
            if (!fs::exists(comp_filepath)) continue;

            // --- Lazy Load Strategy ---
            // Load heavy reference source image files into memory only when a valid artifact is found
            if (!orig_loaded) {
                if (!load_image_from_file(orig_filepath.c_str(), orig_Y, orig_Cb, orig_Cr, width, height)) {
                    break; // Abort processing this image if source loading fails
                }
                orig_loaded = true;
            }

            // --- Stream Deserialization ---
            std::ifstream in_file(comp_filepath, std::ios::binary);
            if (!in_file.is_open()) continue;

            MyJpegHeader header;
            in_file.read(reinterpret_cast<char*>(&header), sizeof(MyJpegHeader));
            int total_elements = width * height;

            // Reconstruct scaling tables identical to the encoder configuration
            float scaled_q_table_Y[64], scaled_q_table_C[64];
            for (int i = 0; i < 64; i++) {
                scaled_q_table_Y[i] = std::clamp(std::floor((STD_QUANT_TABLE[i] * header.quality_scale + 50) / 100.0f), 1.0f, 255.0f);
                scaled_q_table_C[i] = std::clamp(std::floor((STD_CHROMA_QUANT_TABLE[i] * header.quality_scale + 50) / 100.0f), 1.0f, 255.0f);
            }

            // Decode individual planar RLE streams
            std::vector<float> recon_quant_Y(total_elements, 0.0f), recon_quant_Cb(total_elements, 0.0f), recon_quant_Cr(total_elements, 0.0f);
            
            decode_channel_rle(in_file, recon_quant_Y, total_elements);
            decode_channel_rle(in_file, recon_quant_Cb, total_elements);
            decode_channel_rle(in_file, recon_quant_Cr, total_elements);
            in_file.close();

            // --- Inverse Spatial Transformation (IDCT Pipeline) ---
            std::vector<float> final_pixels_Y(total_elements, 0.0f), final_pixels_Cb(total_elements, 0.0f), final_pixels_Cr(total_elements, 0.0f);

            for (int y = 0; y < height; y += 8) {
                for (int x = 0; x < width; x += 8) {
                    inverse_idct_block(recon_quant_Y, final_pixels_Y, scaled_q_table_Y, width, x, y);
                    inverse_idct_block(recon_quant_Cb, final_pixels_Cb, scaled_q_table_C, width, x, y);
                    inverse_idct_block(recon_quant_Cr, final_pixels_Cr, scaled_q_table_C, width, x, y);
                }
            }

            // --- Quantitative Quality Assessment ---
            double psnr = calculate_psnr(orig_Y, final_pixels_Y);
            double ssim = calculate_ssim(orig_Y, final_pixels_Y, width, height);

            std::cout << std::left << std::setw(30) << matched_comp_name + ".myjpeg"
                << " | PSNR: " << std::fixed << std::setprecision(2) << psnr << " dB"
                << " | SSIM: " << std::fixed << std::setprecision(4) << ssim << "\n";

            // --- Color Space Conversion & Raster Reconstruction (YCbCr to RGB) ---
            std::vector<unsigned char> img_data_rgb(total_elements * 3);
            for (int i = 0; i < total_elements; ++i) {
                const float Y = final_pixels_Y[i];
                const float Cb = final_pixels_Cb[i] - 128.0f;
                const float Cr = final_pixels_Cr[i] - 128.0f;

                const float R = Y + 1.402f * Cr;
                const float G = Y - 0.344136f * Cb - 0.714136f * Cr;
                const float B = Y + 1.772f * Cb;

                img_data_rgb[i * 3] = static_cast<unsigned char>(std::clamp(R, 0.0f, 255.0f));
                img_data_rgb[i * 3 + 1] = static_cast<unsigned char>(std::clamp(G, 0.0f, 255.0f));
                img_data_rgb[i * 3 + 2] = static_cast<unsigned char>(std::clamp(B, 0.0f, 255.0f));
            }

            // Serialize reconstructed RGB image to disk for visual verification
            std::string out_png_path = output_dir + "/" + matched_comp_name + "_reconstructed.png";
            stbi_write_png(out_png_path.c_str(), width, height, 3, img_data_rgb.data(), width * 3);

        }
    }

    return 0;
}