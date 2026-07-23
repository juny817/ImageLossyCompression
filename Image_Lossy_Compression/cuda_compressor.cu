#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <windows.h>

#define PI 3.14159265358979323846

// 检查 CUDA 运行时错误的宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA 错误: " << cudaGetErrorString(err) \
                      << " 在行 " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)

// ---------------------------------------------------------
// 1. 编译期常量与查找表 (利用 __constant__ 内存加速)
// ---------------------------------------------------------
__constant__ float d_C_LUT[8];
const float HOST_C_LUT[8] = {
    0.70710678118f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};

__constant__ float d_COS_LUT[8][8];
const float HOST_COS_LUT[8][8] = {
    { 1.00000f,  0.98079f,  0.92388f,  0.83147f,  0.70711f,  0.55557f,  0.38268f,  0.19509f },
    { 1.00000f,  0.83147f,  0.38268f, -0.19509f, -0.70711f, -0.98079f, -0.92388f, -0.55557f },
    { 1.00000f,  0.55557f, -0.38268f, -0.98079f, -0.70711f,  0.19509f,  0.92388f,  0.83147f },
    { 1.00000f,  0.19509f, -0.92388f, -0.55557f,  0.70711f,  0.83147f, -0.38268f, -0.98079f },
    { 1.00000f, -0.19509f, -0.92388f,  0.55557f,  0.70711f, -0.83147f, -0.38268f,  0.98079f },
    { 1.00000f, -0.55557f, -0.38268f,  0.98079f, -0.70711f, -0.19509f,  0.92388f, -0.83147f },
    { 1.00000f, -0.83147f,  0.38268f,  0.19509f, -0.70711f,  0.98079f, -0.92388f,  0.55557f },
    { 1.00000f, -0.98079f,  0.92388f, -0.83147f,  0.70711f, -0.55557f,  0.38268f, -0.19509f }
};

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

// ---------------------------------------------------------
// 2. I/O 与数据生成模块 (Host 端独立调度)
// ---------------------------------------------------------
bool load_image_from_file(const char* filepath, std::vector<float>& out_buffer, int& out_width, int& out_height) {
    int raw_w, raw_h, raw_c;
    unsigned char* data = stbi_load(filepath, &raw_w, &raw_h, &raw_c, 1);
    if (!data) return false;

    out_width = raw_w - (raw_w % 8);
    out_height = raw_h - (raw_h % 8);

    out_buffer.resize(out_width * out_height);
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            out_buffer[y * out_width + x] = static_cast<float>(data[y * raw_w + x]);
        }
    }
    stbi_image_free(data);
    return true;
}

void generate_synthetic_image(int target_width, int target_height, std::vector<float>& out_buffer, int& out_width, int& out_height) {
    out_width = target_width - (target_width % 8);
    out_height = target_height - (target_height % 8);
    out_buffer.resize(out_width * out_height);

    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            float val = 128.0f + 50.0f * sinf(x * 0.05f) * cosf(y * 0.05f) + 20.0f * sinf(x * 0.5f);
            if (val < 0.0f) val = 0.0f;
            if (val > 255.0f) val = 255.0f;
            out_buffer[y * out_width + x] = val;
        }
    }
}

bool save_image_to_png(const char* filepath, const std::vector<float>& float_buffer, int width, int height) {
    std::vector<unsigned char> final_pixels(width * height);
    for (int i = 0; i < width * height; ++i) {
        float val = float_buffer[i];
        if (val < 0.0f) val = 0.0f;
        if (val > 255.0f) val = 255.0f;
        final_pixels[i] = static_cast<unsigned char>(val);
    }
    return stbi_write_png(filepath, width, height, 1, final_pixels.data(), width) != 0;
}

void generate_quantization_table(int quality_factor, float* out_q_table) {
    int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
    for (int i = 0; i < 64; i++) {
        out_q_table[i] = std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f);
        if (out_q_table[i] < 1.0f) out_q_table[i] = 1.0f;
        if (out_q_table[i] > 255.0f) out_q_table[i] = 255.0f;
    }
}

// ---------------------------------------------------------
// 3. CUDA 核函数 (Kernel)
// ---------------------------------------------------------
__global__ void dct_compression_kernel(
    const float* __restrict__ input_image,
    float* __restrict__ output_image,
    const float* __restrict__ q_table,
    int width, int height,
    int* __restrict__ global_zero_counter)
{
    int block_x = blockIdx.x * blockDim.x + threadIdx.x;
    int block_y = blockIdx.y * blockDim.y + threadIdx.y;

    int start_x = block_x * 8;
    int start_y = block_y * 8;

    if (start_x >= width || start_y >= height) return;

    float local_block[8][8];
    float dct_block[8][8] = { 0.0f };
    int local_zero_count = 0;

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            int g_idx = (start_y + y) * width + (start_x + x);
            local_block[y][x] = input_image[g_idx] - 128.0f;
        }
    }

    float temp_block[8][8] = { 0.0f };
    for (int y = 0; y < 8; ++y) {
        for (int u = 0; u < 8; ++u) {
            float sum = 0.0f;
            for (int x = 0; x < 8; ++x) {
                sum += local_block[y][x] * d_COS_LUT[x][u];
            }
            temp_block[y][u] = 0.5f * d_C_LUT[u] * sum;
        }
    }

    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
            for (int y = 0; y < 8; ++y) {
                sum += temp_block[y][u] * d_COS_LUT[y][v];
            }
            dct_block[v][u] = 0.5f * d_C_LUT[v] * sum;
        }
    }

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            int q_idx = y * 8 + x;
            dct_block[y][x] = roundf(dct_block[y][x] / q_table[q_idx]);
            if (dct_block[y][x] == 0.0f) {
                local_zero_count++;
            }
        }
    }

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            int q_idx = y * 8 + x;
            dct_block[y][x] = dct_block[y][x] * q_table[q_idx];
        }
    }

    float temp_idct[8][8] = { 0.0f };
    for (int u = 0; u < 8; ++u) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += d_C_LUT[v] * dct_block[v][u] * d_COS_LUT[y][v];
            }
            temp_idct[y][u] = 0.5f * sum;
        }
    }

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += d_C_LUT[u] * temp_idct[y][u] * d_COS_LUT[x][u];
            }
            float pixel_val = 0.5f * sum + 128.0f;
            int g_idx = (start_y + y) * width + (start_x + x);
            output_image[g_idx] = pixel_val;
        }
    }

    atomicAdd(global_zero_counter, local_zero_count);
}

// ---------------------------------------------------------
// 4. 主管线调度
// ---------------------------------------------------------
int main() {
    SetConsoleOutputCP(CP_UTF8);

    int width = 0, height = 0;
    std::vector<float> h_input_f;

    // ==========================================
    // 灵活控制输入源：注释掉其中一种方式即可切换
    // ==========================================

    // 方式 A：加载真实图像
    // if (!load_image_from_file("assets/input.jpg", h_input_f, width, height)) {
    //     std::cerr << "致命错误：无法读取输入文件！" << std::endl;
    //     return 1;
    // }

    // 方式 B：生成 8K 级别自定义合成矩阵
    int custom_width = 7680;
    int custom_height = 4320;
    std::cout << "Initializing synthetic test data..." << std::endl;
    generate_synthetic_image(custom_width, custom_height, h_input_f, width, height);

    std::cout << "CUDA device initialization: Effective computation resolution is " << width << " x " << height << std::endl;

    float h_q_table[64];
    generate_quantization_table(15, h_q_table);

    // 分配显存
    float* d_input = nullptr, * d_output = nullptr, * d_q_table = nullptr;
    int* d_zero_counter = nullptr;
    size_t img_bytes = width * height * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_input, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_q_table, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zero_counter, sizeof(int)));


    // 常量内存拷贝
    CUDA_CHECK(cudaMemcpyToSymbol(d_C_LUT, HOST_C_LUT, sizeof(HOST_C_LUT)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_COS_LUT, HOST_COS_LUT, sizeof(HOST_COS_LUT)));

    // 网格与线程块划分
    dim3 blockDim(16, 16);
    dim3 gridDim((width / 8 + blockDim.x - 1) / blockDim.x,
        (height / 8 + blockDim.y - 1) / blockDim.y);

    // 严格锁定计时范围：包含 Host <-> Device 显存搬运开销与 GPU Kernel 计算
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::cout << "Initiating CUDA heterogeneous parallel core computing..." << std::endl;
    CUDA_CHECK(cudaEventRecord(start));

    // 数据拷贝入显存
    CUDA_CHECK(cudaMemcpy(d_input, h_input_f.data(), img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_table, h_q_table, 64 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_zero_counter, 0, sizeof(int)));

    dct_compression_kernel << <gridDim, blockDim >> > (d_input, d_output, d_q_table, width, height, d_zero_counter);

    // 取回数据
    std::vector<float> h_output_f(width * height);
    int h_total_zeros = 0;
    CUDA_CHECK(cudaMemcpy(h_output_f.data(), d_output, img_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_total_zeros, d_zero_counter, sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "CUDA End-to-End Pipeline Time (including PCIe Transfer): " << (milliseconds / 1000.0f) << " seconds" << std::endl;

    long long total_elements = (long long)width * height;
    double sparsity = (static_cast<double>(h_total_zeros) / total_elements) * 100.0;

    std::cout << "----------------------------------------" << std::endl;
    std::cout << "[CUDA Compression Quantification Proof]" << std::endl;
    std::cout << "Total Elements: " << total_elements << " floats" << std::endl;
    std::cout << "Quantized Zeros: " << h_total_zeros << std::endl;
    std::cout << "Data sparsity: " << sparsity << " %" << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    std::cout << "CUDA: Saving reconstructed image..." << std::endl;
    if (save_image_to_png("assets/output_cuda_synthetic_compressed.png", h_output_f, width, height)) {
        std::cout << "CUDA Test Successfully Completed! Output saved." << std::endl;
    }
    else {
        std::cerr << "Fatal Error: File save failed!" << std::endl;
    }

    // 释放资源
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_q_table);
    cudaFree(d_zero_counter);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}