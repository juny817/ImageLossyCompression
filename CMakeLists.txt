cmake_minimum_required(VERSION 3.20)

# Project definition supporting C++ and CUDA languages for heterogeneous acceleration
project(HPC_Image_Compression LANGUAGES CXX CUDA)

# Enforce strict C++17 and CUDA 17 standards across all compilation units
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Global include directories for shared common headers and third-party libraries
include_directories(${CMAKE_SOURCE_DIR}/Image_Lossy_Compression/src/common)

# =============================================================================
# External Dependencies Configuration
# =============================================================================

# Find OpenMP component strictly for CXX to avoid compilation conflicts with NVCC
find_package(OpenMP COMPONENTS CXX REQUIRED)

# Find MPI framework (Microsoft MPI SDK / OpenMPI runtime)
find_package(MPI REQUIRED)

# =============================================================================
# Core Static Library Definition
# Contains CPU routines, 2D-DCT, RLE serialization, Huffman tables, and metrics
# =============================================================================
add_library(common_lib STATIC 
    Image_Lossy_Compression/src/common/utils.cpp 
    Image_Lossy_Compression/src/common/utils.hpp 
    Image_Lossy_Compression/src/common/stb_image.h
    Image_Lossy_Compression/src/common/stb_image_write.h
    Image_Lossy_Compression/src/common/metrics.hpp
    Image_Lossy_Compression/src/common/metrics.cpp
)

# =============================================================================
# Isolated GPU CUDA Utility Library
# Encapsulates CUDA device kernels and memory management routines (utils.cu)
# =============================================================================
add_library(cuda_utils STATIC 
    Image_Lossy_Compression/src/common/utils.cu
)
target_link_libraries(cuda_utils PRIVATE common_lib)

# =============================================================================
# Executable Targets Definition
# =============================================================================

# 1. OpenMP Multithreaded Shared-Memory Pipeline
add_executable(compress_omp Image_Lossy_Compression/src/openmp/main_omp.cpp)
target_link_libraries(compress_omp PRIVATE common_lib OpenMP::OpenMP_CXX)

# 2. Pure CUDA Heterogeneous Acceleration Pipeline
add_executable(compress_cuda Image_Lossy_Compression/src/cuda/main_cuda.cu)
target_link_libraries(compress_cuda PRIVATE common_lib cuda_utils)
# Target compute capability architectures (Turing = 75, Ampere = 80/86)
set_target_properties(compress_cuda PROPERTIES CUDA_ARCHITECTURES "75;80;86")

# 3. MPI Distributed Cluster Pipeline
add_executable(compress_mpi Image_Lossy_Compression/src/mpi/main_mpi.cpp)
target_link_libraries(compress_mpi PRIVATE common_lib MPI::MPI_CXX)

# 4. Universal Decoder & Quantitative Evaluation Engine (Phase V)
add_executable(decoder Image_Lossy_Compression/src/openmp/decoder.cpp)
target_link_libraries(decoder PRIVATE common_lib)

# 5. Serial (Baseline)
add_executable(compress_serial Image_Lossy_Compression/src/serial/compress_serial.cpp)
target_link_libraries(compress_serial PRIVATE common_lib)