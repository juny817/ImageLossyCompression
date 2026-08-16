#include "utils.hpp"
#include <iostream>

// =========================================================
// 错误检查函数实现
// =========================================================
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at: " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        exit(EXIT_FAILURE);
    }
}

// =========================================================
// GPU 端常量表定义 (__constant__)
// 使用常量内存可以显著提高查找表的读取速度
// =========================================================
__constant__ float d_COS_LUT[8][8];
__constant__ float d_C_LUT[8];

// =========================================================
// 宿主机函数：用于将 CPU 端的常量表拷贝到 GPU 常量内存
// =========================================================
void copy_constants_to_gpu() {
    // 显式引用外部定义好的 LUT，由于utils.cpp中是 extern const，这里直接引用
    extern const float COS_LUT[8][8];
    extern const float C_LUT[8];

    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_COS_LUT, COS_LUT, 64 * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_C_LUT, C_LUT, 8 * sizeof(float)));
}

// =========================================================
// CUDA 核函数：执行二维 DCT 和量化
// 线程网格设计：每个线程块处理一个 8x8 的宏块。
// 每个线程块内有 8x8=64 个线程，每个线程计算 DCT 结果矩阵中的一个元素。
// =========================================================
__global__ void forward_dct_quantize_kernel(const float* input, float* output, const float* q_table, int width, int height) {
    // 计算当前线程在图像中的绝对坐标 (x, y)
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 边界检查
    if (x >= width || y >= height) return;

    // 当前线程在当前 8x8 宏块内的局部坐标 (u, v)
    int u = threadIdx.x;
    int v = threadIdx.y;

    // 当前宏块的左上角绝对坐标
    int start_x = blockIdx.x * blockDim.x;
    int start_y = blockIdx.y * blockDim.y;

    // --- 执行二维 DCT 计算 ---
    // 公式: F(u,v) = (1/4) * C(u) * C(v) * sum_{x=0}^{7} sum_{y=0}^{7} f(x,y) * cos[...] * cos[...]
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            // 获取输入像素，并进行零电平平移 (-128)
            // 注意这里要检查像素边界，因为图像可能不是8的整数倍（但在预处理中我们对齐了）
            int pixel_x = start_x + i;
            int pixel_y = start_y + j;
            float pixel_val = input[pixel_y * width + pixel_x] - 128.0f;

            // 使用 GPU 常量内存中的 COS_LUT
            sum += pixel_val * d_COS_LUT[i][u] * d_COS_LUT[j][v];
        }
    }

    // 乘以系数 C(u) * C(v)
    float dct_val = 0.25f * d_C_LUT[u] * d_C_LUT[v] * sum;

    // --- 执行量化 ---
    // 根据局部坐标从全局内存读取对应的量化步长
    float q_step = q_table[v * 8 + u];

    // 使用 std::round 的 GPU 版本
    float quantized_val = roundf(dct_val / q_step);

    // 将结果写回全局内存
    output[y * width + x] = quantized_val;
}

// =========================================================
// 宿主机封装函数：负责 GPU 内存管理、数据拷贝和核函数启动
// =========================================================
void run_dct_quantize_on_gpu(const std::vector<float>& h_input,
    std::vector<float>& h_output,
    const float* h_q_table,
    int width, int height) {
    int size = width * height * sizeof(float);
    int q_size = 64 * sizeof(float);

    float* d_input, * d_output, * d_q_table;

    // 1. 分配 GPU 全局内存
    CHECK_CUDA_ERROR(cudaMalloc(&d_input, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_output, size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_q_table, q_size));

    // 2. 将数据从宿主机(CPU)拷贝到设备(GPU)
    CHECK_CUDA_ERROR(cudaMemcpy(d_input, h_input.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_q_table, h_q_table, q_size, cudaMemcpyHostToDevice));

    // 3. 配置线程块和线程网格
    // 每个块处理 8x8 个像素
    dim3 blockSize(8, 8);
    // 网格覆盖整张图像，向上取整以防边界对不齐
    dim3 gridSize((width + 7) / 8, (height + 7) / 8);

    // 4. 启动核函数
    forward_dct_quantize_kernel << <gridSize, blockSize >> > (d_input, d_output, d_q_table, width, height);

    // 检查核函数启动是否有错
    CHECK_CUDA_ERROR(cudaGetLastError());

    // 同步，等待所有线程完成，准备拷贝数据（可选，但在下文memcpy前必须完成）
    // CHECK_CUDA_ERROR(cudaDeviceSynchronize()); 

    // 5. 将结果从设备(GPU)拷贝回宿主机(CPU)
    CHECK_CUDA_ERROR(cudaMemcpy(h_output.data(), d_output, size, cudaMemcpyDeviceToHost));

    // 6. 释放 GPU 内存
    CHECK_CUDA_ERROR(cudaFree(d_input));
    CHECK_CUDA_ERROR(cudaFree(d_output));
    CHECK_CUDA_ERROR(cudaFree(d_q_table));
}