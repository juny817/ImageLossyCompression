#ifndef HPC_COMPRESSION_METRICS_HPP
#define HPC_COMPRESSION_METRICS_HPP

#include <vector>

/**
  * @brief Calculates the Peak Signal-to-Noise Ratio (PSNR) between the original and reconstructed Luma (Y) channels.
  * @param original_Y Reference original Y channel buffer.
  * @param reconstructed_Y Reconstructed/decompressed Y channel buffer.
  * @return Double value representing PSNR in decibels (dB). Returns 100.0 dB for near-perfect reconstruction.
  */
double calculate_psnr(const std::vector<float>& original_Y, const std::vector<float>& reconstructed_Y);

/**
 * @brief Calculates the structural similarity (SSIM) index between the original and reconstructed
 *        Luma (Y) channels, mapped strictly to the 8x8 macroblock architecture.
 * @param original_Y Reference original Y channel buffer.
 * @param reconstructed_Y Reconstructed/decompressed Y channel buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @return Average SSIM index ranging from 0.0 to 1.0 (1.0 indicates identical structure).
 */
double calculate_ssim(const std::vector<float>& original_Y, const std::vector<float>& reconstructed_Y, int width, int height);

#endif // HPC_COMPRESSION_METRICS_HPP