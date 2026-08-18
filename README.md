# HPC Image Lossy Compression Pipeline (OpenMP, CUDA, & MPI)

This repository implements a high-performance image compression and reconstruction pipeline leveraging the 2D Discrete Cosine Transform (DCT), Lossy Quantization, Run-Length Encoding (RLE), and Huffman Entropy Coding. 

The project evaluates hardware limits and parallelization paradigms across four distinct computing architectures, implementing a strict **3-Tier Fine-Grained Profiling ($T_{kernel}$, $T_{rle}$, $T_{comm}$)** methodology to isolate compute bounds from interconnect bottlenecks (Amdahl's Law).

## Supported Architectures
1. **Pure Serial (`compress_serial`)**: Single-threaded Von Neumann baseline.
2. **OpenMP (`compress_omp`)**: Shared-Memory Multiprocessing (SMP) utilizing multicore CPU vectorization and L1/L2 cache locality.
3. **CUDA (`compress_cuda`)**: Heterogeneous computing offloading highly parallel matrix math to GPU SIMT cores via PCIe.
4. **MPI (`compress_mpi`)**: Distributed Memory Cluster Execution utilizing Inter-Process Communication (IPC) domain decomposition.

---

## 1. Prerequisites & Dependencies

* **C++ Compiler**: MSVC (Visual Studio 2019/2022) or GCC supporting **C++17**.
* **CMake**: Version 3.15 or higher.
* **CUDA Toolkit**: Version 11.0+ (Requires NVIDIA GPU with Compute Capability 7.5+).
* **MPI Framework**: Microsoft MPI (MS-MPI) SDK & Runtime (for Windows) or OpenMPI/MPICH (for Linux).
* **Python**: Version 3.8+ with `Pillow` installed (for automated benchmarking and dataset cropping).

---

## 2. Building the Project (Command Line)

We use CMake to orchestrate the build process. Follow these steps from the root directory of the repository:

1. Create and enter the build directory
```cmd
mkdir build
cd build
```

2. Generate the build system (Targeting MSVC 64-bit)
```cmd
cmake -G "Visual Studio 17 2022" -A x64 ..
```

3. Compile specific targets in Release mode (Optimized)
```cmd
cmake --build . --config Release --target compress_serial
```
```cmd
cmake --build . --config Release --target compress_omp
```
```cmd
cmake --build . --config Release --target compress_cuda
```
```cmd
cmake --build . --config Release --target compress_mpi
```
```cmd
cmake --build . --config Release --target decoder
```

*Note: To build everything at once, simply omit the --target <name> flag.*

**Alternative: Visual Studio IDE Setup**
1. Navigate to the build directory.

2. Double-click HPC_Image_Compression.sln to open the solution in Visual Studio.

3. Set the build configuration to Release.

4. Right-click on your desired target (e.g., compress_cuda) in the Solution Explorer and select Build.

## 3. Execution & Usage Guide
All compiled executables are located in the build/Release/ directory.

### Encoders (Compression)
**Usage:** *<executable> <input_directory> <output_directory> <quality_factor>*

**quality_factor:** Integer between 1 and 100 (Higher means better quality, lower compression).

**Examples:**
1. Run Serial Baseline <br>
```cmd
.\Release\compress_serial.exe ../input_images ../output_images 50
```

2. Run OpenMP (SMP) <br>
```cmd
.\Release\compress_omp.exe ../input_images ../output_images 50
```

3. Run CUDA (Heterogeneous)
```cmd
.\Release\compress_cuda.exe ../input_images ../output_images 50
```
4. Run MPI (Distributed - explicitly defining number of ranks)
```cmd
mpiexec -n 8 .\Release\compress_mpi.exe ../input_images ../output_images 50
```

### Universal Decoder (Decompression & Validation)
The decoder reconstructs the .myjpeg artifacts and evaluates Structural Fidelity Metrics (PSNR & SSIM) against the original ground truth.

**Usage:** decoder.exe *<original_dir> <compressed_dir> <validation_output_dir>*

**Example:**
```cmd
.\Release\decoder.exe ../input_images ../output_images ../validation_images
```

## 4. Automated Python Benchmarking
Automated testing and dataset preprocessing scripts are located in the scripts/ directory.

**Note: Ensure Pillow is installed before running:**
```cmd
pip install Pillow
```

Run the benchmark orchestrator from the root directory to generate performance telemetry (Throughput, Speedup, Efficiency): <br>
```cmd
python scripts/benchmark_runner.py
```