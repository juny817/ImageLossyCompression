/**
 * @file metrics.cpp
 * @brief Quantitative Evaluation Metrics (PSNR and SSIM) implementations
 *        for assessing lossy image compression fidelity.
 */

#include "metrics.hpp"
#include <cmath>

 /**
  * @brief Calculates the Peak Signal-to-Noise Ratio (PSNR) between the original and reconstructed Luma (Y) channels.
  * @param original_Y Reference original Y channel buffer.
  * @param reconstructed_Y Reconstructed/decompressed Y channel buffer.
  * @return Double value representing PSNR in decibels (dB). Returns 100.0 dB for near-perfect reconstruction.
  */
double calculate_psnr(const std::vector<float>& original_Y, const std::vector<float>& reconstructed_Y) {
    if (original_Y.size() != reconstructed_Y.size() || original_Y.empty()) return 0.0;

    double mse = 0.0;
    for (size_t i = 0; i < original_Y.size(); ++i) {
        double diff = static_cast<double>(original_Y[i]) - static_cast<double>(reconstructed_Y[i]);
        mse += diff * diff;
    }
    mse /= original_Y.size();

    // Guard against division by zero for identical signals (perfect reconstruction)
    if (mse <= 1e-10) return 100.0;

    // Standard formula: 10 * log10(MAX_I^2 / MSE) where MAX_I = 255.0 for 8-bit images
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

/**
 * @brief Calculates the structural similarity (SSIM) index between the original and reconstructed
 *        Luma (Y) channels, mapped strictly to the 8x8 macroblock architecture.
 * @param original_Y Reference original Y channel buffer.
 * @param reconstructed_Y Reconstructed/decompressed Y channel buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @return Average SSIM index ranging from 0.0 to 1.0 (1.0 indicates identical structure).
 */
double calculate_ssim(const std::vector<float>& original_Y, const std::vector<float>& reconstructed_Y, int width, int height) {
    if (original_Y.size() != reconstructed_Y.size() || original_Y.empty()) return 0.0;

    // International standard stability constants for SSIM calculation (K1 = 0.01, K2 = 0.03, L = 255)
    const double C1 = 6.5025;  // (0.01 * 255)^2
    const double C2 = 58.5225; // (0.03 * 255)^2

    double ssim_sum = 0.0;
    int num_blocks = 0;

    // Iterate over the image using 8x8 macroblock alignment consistent with JPEG spatial partitioning
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            double mu_x = 0.0, mu_y = 0.0;

            // Step 1: Compute local means (mu_x, mu_y) for the 8x8 window
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 8; ++i) {
                    int idx = (y + j) * width + (x + i);
                    mu_x += original_Y[idx];
                    mu_y += reconstructed_Y[idx];
                }
            }
            mu_x /= 64.0;
            mu_y /= 64.0;

            // Step 2: Compute local variances (sigma_x2, sigma_y2) and covariance (sigma_xy)
            double sigma_x2 = 0.0, sigma_y2 = 0.0, sigma_xy = 0.0;
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 8; ++i) {
                    int idx = (y + j) * width + (x + i);
                    double dx = original_Y[idx] - mu_x;
                    double dy = reconstructed_Y[idx] - mu_y;
                    sigma_x2 += dx * dx;
                    sigma_y2 += dy * dy;
                    sigma_xy += dx * dy;
                }
            }
            sigma_x2 /= 64.0;
            sigma_y2 /= 64.0;
            sigma_xy /= 64.0;

            // Step 3: Evaluate SSIM index formula for the current 8x8 block
            double num = (2.0 * mu_x * mu_y + C1) * (2.0 * sigma_xy + C2);
            double den = (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x2 + sigma_y2 + C2);

            ssim_sum += num / den;
            num_blocks++;
        }
    }

    // Return global average SSIM across all macroblocks
    return ssim_sum / num_blocks;
}