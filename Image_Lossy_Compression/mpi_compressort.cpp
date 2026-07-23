#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>
#include <windows.h>

#define PI 3.14159265358979323846

// ---------------------------------------------------------
// 1. 编译期常量与查找表 (保持不变)
// ---------------------------------------------------------
const float C_LUT[8] = {
    0.70710678118f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};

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
// 2. 模块化 I/O 与数据生成 (仅主进程调用)
// ---------------------------------------------------------
bool load_image_from_file(const char* filepath, int cluster_size, std::vector<float>& out_buffer, int& out_width, int& out_height) {
    int raw_w, raw_h, raw_c;
    unsigned char* data = stbi_load(filepath, &raw_w, &raw_h, &raw_c, 1);
    if (!data) return false;

    out_width = raw_w - (raw_w % 8);
    // 强制按集群规模与 8 的公倍数对齐高度
    int block_align = cluster_size * 8;
    out_height = raw_h - (raw_h % block_align);

    out_buffer.resize(out_width * out_height);
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            out_buffer[y * out_width + x] = static_cast<float>(data[y * raw_w + x]);
        }
    }
    stbi_image_free(data);
    return true;
}

void generate_synthetic_image(int target_width, int target_height, int cluster_size, std::vector<float>& out_buffer, int& out_width, int& out_height) {
    out_width = target_width - (target_width % 8);
    // 强制按集群规模与 8 的公倍数对齐高度
    int block_align = cluster_size * 8;
    out_height = target_height - (target_height % block_align);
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
// 3. 本地单条带 8x8 宏块处理核心算法 (保持不变)
// ---------------------------------------------------------
int process_strip_blocks(const std::vector<float>& local_input, std::vector<float>& local_output, const float* q_table, int width, int local_height) {
    int zero_count = 0;
    int num_blocks_y = local_height / 8;
    int num_blocks_x = width / 8;

    for (int by = 0; by < num_blocks_y; ++by) {
        for (int bx = 0; bx < num_blocks_x; ++bx) {
            int start_x = bx * 8;
            int start_y = by * 8;
            float local_block[8][8];
            float dct_block[8][8] = { 0.0f };

            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    local_block[y][x] = local_input[(start_y + y) * width + (start_x + x)] - 128.0f;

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
                    local_output[(start_y + y) * width + start_x + x] = 0.5f * sum + 128.0f;
                }
            }
        }
    }
    return zero_count;
}

// ---------------------------------------------------------
// 4. MPI 主管线调度
// ---------------------------------------------------------
/*
* How to run program:
* 1. Go to release folder (inside must have .exe, if don't have change platform to release, architecture x64 and click rebuild solution)
* 2. Open cmd and locate release folder
* 3. Execute this command: mpiexec -n 4 Image_Lossy_Compression.exe (-n <number> means number of processes)
*/
int main(int argc, char* argv[]) {
    SetConsoleOutputCP(CP_UTF8);
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int width = 0, height = 0;
    std::vector<float> h_input_f;
    std::vector<float> h_q_table(64, 0.0f);

    // ==========================================
    // 数据准备阶段：仅由主进程 (Rank 0) 执行
    // ==========================================
    if (rank == 0) {
        // 方式 A: 读取真实文件
        // if (!load_image_from_file("assets/input.jpg", size, h_input_f, width, height)) {
        //     std::cerr << "Fatal Error: Rank 0 cannot read image." << std::endl;
        //     MPI_Abort(MPI_COMM_WORLD, 1);
        // }

        // 方式 B: 生成自定义 8K 级别合成矩阵
        int custom_width = 7680;
        int custom_height = 4320;
        std::cout << "Rank 0: Generating synthetic matrix..." << std::endl;
        generate_synthetic_image(custom_width, custom_height, size, h_input_f, width, height);

        std::cout << "MPI Cluster Initialized: Resolution " << width << " x " << height << ", Processes: " << size << std::endl;

        generate_quantization_table(15, h_q_table.data());
    }

    // 广播基础元数据至全网节点
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_q_table.data(), 64, MPI_FLOAT, 0, MPI_COMM_WORLD);

    int local_height = height / size;
    int local_elements = width * local_height;

    // 所有进程分配本地缓存区
    std::vector<float> local_input(local_elements);
    std::vector<float> local_output(local_elements, 0.0f);

    // ==========================================
    // 并行计算与通信计时起点
    // ==========================================
    MPI_Barrier(MPI_COMM_WORLD); // 强制所有节点在此对齐，确保计时严谨
    double start_time = MPI_Wtime();

    // 1. 分发数据条带
    MPI_Scatter(h_input_f.data(), local_elements, MPI_FLOAT,
        local_input.data(), local_elements, MPI_FLOAT,
        0, MPI_COMM_WORLD);

    // 2. 本地核心计算
    int local_zeros = process_strip_blocks(local_input, local_output, h_q_table.data(), width, local_height);

    // 3. 全局归约零值
    int total_zeros = 0;
    MPI_Reduce(&local_zeros, &total_zeros, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // 4. 汇聚处理结果
    std::vector<float> h_output_f;
    if (rank == 0) h_output_f.resize(width * height);

    MPI_Gather(local_output.data(), local_elements, MPI_FLOAT,
        h_output_f.data(), local_elements, MPI_FLOAT,
        0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    // ==========================================
    // 结果评估与写盘 (仅 Rank 0)
    // ==========================================
    if (rank == 0) {
        double elapsed = end_time - start_time;
        std::cout << "MPI Distributed Pipeline Time (Comm + Calc): " << elapsed << " seconds" << std::endl;

        long long total_elements = (long long)width * height;
        double sparsity = (static_cast<double>(total_zeros) / total_elements) * 100.0;

        std::cout << "----------------------------------------" << std::endl;
        std::cout << "[MPI Compression Quantification Proof]" << std::endl;
        std::cout << "Total Elements: " << total_elements << " floats" << std::endl;
        std::cout << "Quantized Zeros: " << total_zeros << std::endl;
        std::cout << "Data Sparsity: " << sparsity << " %" << std::endl;
        std::cout << "----------------------------------------" << std::endl;

        std::cout << "Rank 0: Saving reconstructed image..." << std::endl;
        if (save_image_to_png("assets/output_mpi_synthetic_compressed.png", h_output_f, width, height)) {
            std::cout << "MPI Test Successfully Completed! Output saved." << std::endl;
        }
        else {
            std::cerr << "Fatal Error: File save failed!" << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}