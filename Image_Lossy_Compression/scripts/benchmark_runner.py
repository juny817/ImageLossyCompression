"""
@file benchmark_runner.py
@brief Automated HPC Benchmarking and Telemetry Orchestration Pipeline.

Technical Details:
- Orchestrates Heterogeneous Executables (Serial, OpenMP, CUDA, MPI).
- Implements Regex-based telemetry parsing for 3-Tier Profiling (Kernel, RLE, Comm).
- Automates Scalability, Rate-Distortion, and Heterogeneous Overheads extraction.
- Fuses quantitative fidelity metrics (PSNR/SSIM) decoded from binary bitstreams.
"""

import os
import subprocess
import re
import csv
import time
import sys
from PIL import Image

# ==============================================================================
# Path Resolution and Validation Environment
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INNER_DIR = os.path.dirname(SCRIPT_DIR)
BASE_DIR = os.path.dirname(INNER_DIR)
BUILD_DIR = os.path.join(BASE_DIR, "build", "Release")
WORK_DIR = os.path.join(BASE_DIR, "build")

# Executable Targets
OMP_EXE = os.path.join(BUILD_DIR, "compress_omp.exe")
CUDA_EXE = os.path.join(BUILD_DIR, "compress_cuda.exe")
MPI_EXE = "mpiexec"  # MS-MPI execution launcher
MPI_TARGET = os.path.join(BUILD_DIR, "compress_mpi.exe")
DECODER_EXE = os.path.join(BUILD_DIR, "decoder.exe")
SERIAL_EXE = os.path.join(BUILD_DIR, "compress_serial.exe") # [FIXED] Removed trailing backslash

# Architecture suffix mapping for decoding correlation
ARCH_SUFFIX_MAP = {"Serial": "_serial", "OpenMP": "_omp", "CUDA": "_cuda", "MPI": "_mpi"}

# ==============================================================================
# Telemetry Parsing Module (3-Tier Profiling Enabled)
# ==============================================================================

def parse_output(output, arch, cores):
    """
    Parses standard console output from C++ executables using advanced regular expressions.
    Upgraded to capture 3-Tier Profiling (Kernel, RLE, Comm) instead of a monolithic compute time.
    """
    results = []
    
    # Regex designed to strictly match the updated C++ 3-Tier telemetry stdout
    # Format: Processed: <file> | Kernel_s: <val> | RLE_s: <val> | Comm_s: <val> | Throughput: <val> MP/s | Compression Ratio: <val>x
    pattern = re.compile(
        r"Processed:\s+(.*?)\s+\|\s+"
        r"Kernel_s:\s+([\d\.]+)\s+\|\s+"
        r"RLE_s:\s+([\d\.]+)\s+\|\s+"
        r"Comm_s:\s+([\d\.]+)\s+\|\s+"
        r"Throughput:\s+([\d\.]+)\s+MP/s\s+\|\s+"
        r"Compression Ratio:\s+([\d\.]+)x"
    )
    
    for match in pattern.finditer(output):
        filename = match.group(1).strip()
        t_kernel = float(match.group(2))
        t_rle = float(match.group(3))
        t_comm = float(match.group(4))
        throughput = match.group(5)
        c_ratio = match.group(6)
        
        # Calculate Total Pipeline Time mathematically to ensure consistency
        t_total = t_kernel + t_rle + t_comm
        
        results.append({
            "Architecture": arch,
            "Cores/Threads": cores,
            "Filename": filename,     
            "Kernel Time (s)": f"{t_kernel:.6f}",
            "RLE Time (s)": f"{t_rle:.6f}",
            "Comm Time (s)": f"{t_comm:.6f}",
            "Total Time (s)": f"{t_total:.6f}",
            "Throughput (MP/s)": throughput,
            "Compression Ratio": c_ratio
        })
        
    if not results and "Processed" in output:
        print(f"    [WARNING] Found output but regex matching failed. Raw string divergence:\n{output}")
        
    return results

# ==============================================================================
# Execution Driver Module
# ==============================================================================

def run_architecture_tests(arch_name, cores_list, run_type, in_dir, out_dir, q_factor=15):
    """
    Orchestrates the specified architecture executable across a hardware concurrency gradient.
    Handles dynamic environmental injections (e.g., OMP_NUM_THREADS) and IPC launchers (mpiexec).
    """
    q_str = str(q_factor)
    all_results = []
    print(f"\n[+] Initiating {arch_name} Architectural Benchmarks...")
    
    for cores in cores_list:
        if run_type == "omp":
            print(f"    -> Dispatching via OpenMP (OMP_NUM_THREADS = {cores})")
            os.environ["OMP_NUM_THREADS"] = str(cores)
            cmd = [OMP_EXE, in_dir, out_dir, q_str]
        elif run_type == "mpi":
            print(f"    -> Dispatching via MS-MPI (mpiexec -n {cores})")
            cmd = [MPI_EXE, "-n", str(cores), os.path.join("Release", "compress_mpi.exe"), in_dir, out_dir, q_str]
        elif run_type == "cuda":
            print("    -> Dispatching via CUDA (SIMT GPU Execution)")
            cmd = [CUDA_EXE, in_dir, out_dir, q_str]
        elif run_type == "serial":
            print(f"    -> Dispatching Pure Serial Baseline")
            cmd = [SERIAL_EXE, in_dir, out_dir, q_str]
        else:
            break

        # Execute subprocess blockingly and capture stdout telemetry
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK_DIR)
        
        if result.returncode != 0:
            print(f"    [!] Subprocess Fatal Error in {arch_name} (Concurrency={cores}):\n{result.stderr}")
            continue
            
        parsed = parse_output(result.stdout, arch_name, cores)
        all_results.extend(parsed)
        time.sleep(1) # Cooldown buffer to prevent thermal throttling / OS Jitter
        
    return all_results

# ==============================================================================
# Fidelity Evaluation Decoder Module
# ==============================================================================

def run_decoder(input_dir, compressed_dir, output_dir):
    """
    Executes the universal decompression utility.
    Extracts and maps quantitative visual fidelity metrics (PSNR, SSIM) from the reconstructed bitstreams.
    """
    print("\n[+] Initializing Universal Image Decoder & Quality Evaluation (PSNR/SSIM)...")
    
    cmd = [DECODER_EXE, input_dir, compressed_dir, output_dir]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK_DIR)
    
    if result.returncode != 0:
        print(f"    [!] Error running Decoder utility:\n{result.stderr}")
        return {}

    metrics_map = {}
    pattern = re.compile(r"^(.*?\.myjpeg)\s+\|\s+PSNR:\s+([\d\.]+)\s+dB\s+\|\s+SSIM:\s+([\d\.]+)", re.MULTILINE)
    
    for match in pattern.finditer(result.stdout):
        comp_filename = match.group(1).strip()
        metrics_map[comp_filename] = {
            "PSNR (dB)": match.group(2), 
            "SSIM": match.group(3)
        }
        
    print(f"    -> Successfully evaluated {len(metrics_map)} compressed artifacts.")
    return metrics_map

# ==============================================================================
# Benchmark Pipelines
# ==============================================================================

def run_scaling_benchmark(omp_threads_list, mpi_ranks_list, output_csv, source_image_folder, output_image_folder):
    """
    Scalability Benchmark Pipeline (Amdahl's Law validation).
    Evaluates execution speedup and efficiency over varying core/rank gradients.
    """
    in_dir = f"../Image_Lossy_Compression/input_images/{source_image_folder}"
    comp_dir = f"../Image_Lossy_Compression/output_images/{output_image_folder}"
    val_dir = f"../Image_Lossy_Compression/validation_images/{output_image_folder}"

    # 1. Execute Matrix
    results_serial = run_architecture_tests("Serial", ["1"], "serial", in_dir, comp_dir, 15)
    results_omp  = run_architecture_tests("OpenMP", omp_threads_list, "omp", in_dir, comp_dir, 15)
    results_cuda = run_architecture_tests("CUDA", ["GPU"], "cuda", in_dir, comp_dir, 15)
    results_mpi  = run_architecture_tests("MPI", mpi_ranks_list, "mpi", in_dir, comp_dir, 15)

    final_results = results_serial + results_omp + results_cuda + results_mpi
    
    if not final_results:
        print("\n[FAILED] Telemetry array is empty. Aborting pipeline.")
        return

    # 2. Establish Amdahl's Law Baseline (T_serial)
    baselines = {}
    for r in final_results:
        if r["Architecture"] == "Serial":
            baselines[r["Filename"]] = float(r["Total Time (s)"])
            
    # 3. Compute Accelerations Metrics
    for r in final_results:
        filename = r["Filename"]
        t_par = float(r["Total Time (s)"])
        cores = r["Cores/Threads"]
        
        if filename in baselines:
            t_ser = baselines[filename]
            speedup = t_ser / t_par if t_par > 0 else 0
            r["Speedup"] = f"{speedup:.4f}"
            
            if cores == "GPU" or r["Architecture"] == "Serial":
                r["Efficiency (%)"] = "N/A"
            else:
                try:
                    c_num = int(cores)
                    efficiency = (speedup / c_num) * 100
                    r["Efficiency (%)"] = f"{efficiency:.2f}%"
                except ValueError:
                    r["Efficiency (%)"] = "N/A"
        else:
            r["Speedup"] = "N/A"
            r["Efficiency (%)"] = "N/A"

    # 4. Integrate Quantitative Fidelity
    metrics_map = run_decoder(in_dir, comp_dir, val_dir)
    
    for r in final_results:
        base_name = os.path.splitext(r["Filename"])[0]
        target_myjpeg = f"{base_name}{ARCH_SUFFIX_MAP[r['Architecture']]}.myjpeg"
        
        if target_myjpeg in metrics_map:
            r["PSNR (dB)"] = metrics_map[target_myjpeg]["PSNR (dB)"]
            r["SSIM"] = metrics_map[target_myjpeg]["SSIM"]
        else:
            r["PSNR (dB)"] = "N/A"
            r["SSIM"] = "N/A"

    # 5. Data Serialization
    keys = [
        "Architecture", "Cores/Threads", "Filename", 
        "Kernel Time (s)", "RLE Time (s)", "Comm Time (s)", "Total Time (s)", 
        "Throughput (MP/s)", "Compression Ratio", "Speedup", "Efficiency (%)",
        "PSNR (dB)", "SSIM"
    ]
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(final_results)
        
    print(f"\n[SUCCESS] Scalability pipeline completed. Dumped to {output_csv}")

# ==============================================================================
# Utility Module
# ==============================================================================
def generate_cropped_dataset(source_image_path, save_dir):
    """
    Generates standardized square-cropped validation sets across an ultra-dense resolution gradient.
    Ensures identical entropy density across spatial scaling benchmarks.
    Total Resolutions: 10 (ranging from 480p to 8K).
    """
    # High-density resolution matrix strictly adhering to 16:9 aspect ratio
    resolutions = {
        "480p":  (854, 480),     # ~0.4 MP (Ultra-light workload)
        "720p":  (1280, 720),    # ~0.9 MP
        "1080p": (1920, 1080),   # ~2.0 MP (Standard baseline)
        "1440p": (2560, 1440),   # ~3.6 MP
        "1800p": (3200, 1800),   # ~5.7 MP (QHD+ / Intermediate)
        "4K":    (3840, 2160),   # ~8.3 MP (UHD)
        "5K":    (5120, 2880),   # ~14.7 MP (UHD+)
        "6K":    (6144, 3456),   # ~21.2 MP
        "7K":    (7168, 4032),   # ~28.9 MP (Extreme load testing)
        "8K":    (7680, 4320)    # ~33.1 MP (FUHD - Maximum payload)
    }
    
    img = Image.open(source_image_path)
    img_w, img_h = img.size
    print(f"Loaded source tensor: {source_image_path} ({img_w}x{img_h})")
    
    base_name = os.path.splitext(os.path.basename(source_image_path))[0]
    output_dir = os.path.dirname(save_dir)
    
    for name, (target_w, target_h) in resolutions.items():
        if target_w > img_w or target_h > img_h:
            print(f"[!] Warning: Source resolution deficit for {name} ({target_w}x{target_h}). Skipping bounding box.")
            continue
            
        left = (img_w - target_w) / 2
        top = (img_h - target_h) / 2
        right = (img_w + target_w) / 2
        bottom = (img_h + target_h) / 2
        
        cropped_img = img.crop((left, top, right, bottom))
        output_path = os.path.join(output_dir, f"{base_name}_{name}.png")
        cropped_img.save(output_path)
        print(f"[+] Serialized resolution crop ({name}) to: {output_path}")

# ==============================================================================
# Program Entry Point
# ==============================================================================
if __name__ == "__main__":
    print(f"[DEBUG] Target CMake Release Directory: {BUILD_DIR}")

    if not os.path.exists(OMP_EXE):
        print(f"\n[FATAL ERROR] Executable target missing: {OMP_EXE}")
        print("Resolve CMake build pathways or trigger re-compilation.")
        sys.exit(1)

    print("=" * 60)
    print(" HPC Image Compression - Automated Telemetry Pipeline")
    print("=" * 60)

    # run_scaling_benchmark(
    #     omp_threads_list=[16], 
    #     mpi_ranks_list=[8], 
    #     output_csv="results/test_single_image_results.csv", 
    #     source_image_folder="cropped_images",
    #     output_image_folder="test_single_image"
    # )

    omp_scaling_gradients = [1, 2, 4, 8, 16]
    mpi_scaling_gradients = [1, 2, 4, 8, 16] 

    run_scaling_benchmark(
        omp_threads_list=omp_scaling_gradients, 
        mpi_ranks_list=mpi_scaling_gradients, 
        output_csv="results/scaling_efficiency_results.csv", 
        source_image_folder="cropped_images",
        output_image_folder="test_core_efficiency"
    )

    # generate_cropped_dataset("../input_images/test_image1.jpg", "../input_images/cropped_images/")