# HPC Image Lossy Compression Pipeline (OpenMP, CUDA, & MPI)

This repository implements a high-performance image compression and reconstruction pipeline leveraging 2D Discrete Cosine Transform (DCT), quantization, Run-Length Encoding (RLE), and Huffman entropy coding. It supports three parallel computing architectures: **OpenMP** (multithreaded shared-memory), **CUDA** (heterogeneous GPU acceleration), and **MPI** (distributed memory cluster execution).

---

## Table of Contents
1. [Prerequisites & Dependencies](#prerequisites--dependencies)
2. [Building the Project](#building-the-project)
3. [Running Executables via Command Line](#running-executables-via-command-line)
4. [Running Automated Python Benchmarks](#running-automated-python-benchmarks)

---

## Prerequisites & Dependencies

* **C++ Compiler**: MSVC (Visual Studio 2019/2022) or GCC supporting **C++17**.
* **CUDA Toolkit**: Version 11.0 or newer (with an NVIDIA GPU supporting compute capability 7.5+).
* **MPI Framework**: Microsoft MPI (MS-MPI) SDK & Runtime (for Windows).
* **Python**: Version 3.8+ with `PIL` (Pillow) installed for automated benchmarking and dataset cropping.

---

## if dont have build folder in root directory, do this
mkdir build <br>
cd build <br>
e.g. D:\VisualStudioProjects\PDC_Assignment\Image_Lossy_Compression\build>

## update CMake list, only when cmakelists.txt have changes
cmake -G "Visual Studio 17 2022" -A x64 ..

## when code changes, do this
cmake --build . --config Release --target <filter name> <br>
e.g. cmake --build . --config Release --target compress_mpi
![This is filter name](./image1.png)

## run program with command line
.\Release\<file name>.exe <br>
e.g. .\Release\compress_cuda.exe

### for MPI
mpiexec -n 4 .\Release\compress_mpi.exe

## Compression & Decompression
- compress_cuda.exe to compress
- decoder.exe to decompress

## python testing script directory
Image_Lossy_Compression\Image_Lossy_Compression\scripts

## If using Visual Studio
Locate "Image_Lossy_Compression\build"
Find "HPC_Image_Compression.sln"
Double click to open

