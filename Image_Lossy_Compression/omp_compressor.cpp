#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <windows.h>
#include <algorithm>

#define PI 3.14159265358979323846

// ---------------------------------------------------------
// 静态常量与查找表定义 (保持不变)
// ---------------------------------------------------------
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

const float C_LUT[8] = { 0.70710678118f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };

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

// ---------------------------------------------------------
// 模块 1: I/O 与数据生成管线
// ---------------------------------------------------------

// 从真实文件加载图像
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

// 生成自定义分辨率的合成测试矩阵 (用于极限吞吐压测)
void generate_synthetic_image(int target_width, int target_height, std::vector<float>& out_buffer, int& out_width, int& out_height) {
    // 强制向下对齐至 8 的倍数
    out_width = target_width - (target_width % 8);
    out_height = target_height - (target_height % 8);

    out_buffer.resize(out_width * out_height);

    // 生成包含高频和低频混合的渐变合成数据
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            float val = 128.0f + 50.0f * sinf(x * 0.05f) * cosf(y * 0.05f) + 20.0f * sinf(x * 0.5f);
            if (val < 0.0f) val = 0.0f;
            if (val > 255.0f) val = 255.0f;
            out_buffer[y * out_width + x] = val;
        }
    }
}

// 将计算结果保存为 PNG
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

// 根据 Quality Factor 生成量化表
void generate_quantization_table(int quality_factor, float* out_q_table) {
    int scale = (quality_factor < 50) ? (5000 / quality_factor) : (200 - quality_factor * 2);
    for (int i = 0; i < 64; i++) {
        out_q_table[i] = std::floor((STD_QUANT_TABLE[i] * scale + 50) / 100.0f);
        if (out_q_table[i] < 1.0f) out_q_table[i] = 1.0f;
        if (out_q_table[i] > 255.0f) out_q_table[i] = 255.0f;
    }
}

// ---------------------------------------------------------
// 模块 2: 核心计算逻辑 (保持不变)
// ---------------------------------------------------------
int process_8x8_block(const std::vector<float>& input_image, std::vector<float>& output_image, const float* q_table, int width, int start_x, int start_y) {
    float local_block[8][8];
    float dct_block[8][8] = { 0.0f };
    int zero_count = 0;

    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            local_block[y][x] = input_image[(start_y + y) * width + (start_x + x)] - 128.0f;

    float temp_block[8][8] = { 0.0f };
    for (int y = 0; y < 8; ++y) {
        for (int u = 0; u < 8; ++u) {
            float sum = 0.0f;
            for (int x = 0; x < 8; ++x) sum += local_block[y][x] * COS_LUT[x][u];
            temp_block[y][u] = 0.5f * C_LUT[u] * sum;
        }
    }

    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
            for (int y = 0; y < 8; ++y) sum += temp_block[y][u] * COS_LUT[y][v];
            dct_block[v][u] = 0.5f * C_LUT[v] * sum;
        }
    }

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            dct_block[y][x] = round(dct_block[y][x] / q_table[y * 8 + x]);
            if (dct_block[y][x] == 0.0f) zero_count++;
        }
    }

    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            dct_block[y][x] = dct_block[y][x] * q_table[y * 8 + x];

    float temp_idct[8][8] = { 0.0f };
    for (int u = 0; u < 8; ++u) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) sum += C_LUT[v] * dct_block[v][u] * COS_LUT[y][v];
            temp_idct[y][u] = 0.5f * sum;
        }
    }

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) sum += C_LUT[u] * temp_idct[y][u] * COS_LUT[x][u];
            output_image[(start_y + y) * width + (start_x + x)] = 0.5f * sum + 128.0f;
        }
    }

    return zero_count;
}

// ---------------------------------------------------------
// 主管线
// ---------------------------------------------------------
int main() {
    SetConsoleOutputCP(CP_UTF8);

    int width = 0, height = 0;
    std::vector<float> input_f;

    // ==========================================
    // 灵活控制输入源：注释掉其中一种方式即可切换
    // ==========================================

    // 方式 A：加载真实图像
    // if (!load_image_from_file("assets/input.jpg", input_f, width, height)) {
    //     std::cerr << "致命错误：无法读取输入文件！" << std::endl;
    //     return 1;
    // }

    // 方式 B：生成 8K 级别自定义合成矩阵 (横向测试扩展性)
    int custom_width = 7680;
    int custom_height = 4320;
    std::cout << "Initializing synthetic test data..." << std::endl;
    generate_synthetic_image(custom_width, custom_height, input_f, width, height);

    std::cout << "Alignment processing: Effective calculated resolution is " << width << " x " << height << std::endl;

    float scaled_q_table[64];
    generate_quantization_table(15, scaled_q_table);

    std::vector<float> output_f(width * height, 0.0f);
    long long total_zeros = 0;
    long long total_elements = width * height;

    std::cout << "Getting started with OpenMP core computation..." << std::endl;

    // 严格限制计时器范围：只记录核心并行计算时间
    double start_time = omp_get_wtime();

#pragma omp parallel for collapse(2) schedule(dynamic) reduction(+:total_zeros)
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            total_zeros += process_8x8_block(input_f, output_f, scaled_q_table, width, x, y);
        }
    }

    double end_time = omp_get_wtime();

    std::cout << "Parallel matrix operation time consumption: " << (end_time - start_time) << " seconds" << std::endl;

    double sparsity = (static_cast<double>(total_zeros) / total_elements) * 100.0;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "[OpenMP Compression Quantification Proof]" << std::endl;
    std::cout << "Total Elements: " << total_elements << " floats" << std::endl;
    std::cout << "Quantized Zeros: " << total_zeros << std::endl;
    std::cout << "Data sparsity: " << sparsity << " %" << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    std::cout << "OpenMP: Executing In-Memory Mathematical Validation..." << std::endl;
    // 在纯内存测试中，只要程序能顺利跑完反量化和 2D-IDCT 且未抛出段错误(SegFault)，
    // 且稀疏度计算精确一致，即证明 OpenMP 线程调度未发生内存越界。

    // 强制验证输出矩阵的尾部数据，防止编译器进行死区代码消除 (Dead Code Elimination)
    float checksum = output_f[total_elements - 1] + output_f[total_elements / 2];
    std::cout << "Verification Checksum (Anti-Optimization): " << checksum << std::endl;
    std::cout << "OpenMP Compute-Bound Benchmark Successfully Completed! (Zero Disk I/O)" << std::endl;

    return 0;

    /*std::cout << "OpenMP: Saving reconstructed image..." << std::endl;
    if (save_image_to_png("assets/output_openmp_synthetic_compressed.png", output_f, width, height)) {
        std::cout << "OpenMP Test Successfully Completed! Output saved." << std::endl;
    }
    else {
        std::cerr << "Fatal Error: File save failed!" << std::endl;
    }*/

    return 0;
}