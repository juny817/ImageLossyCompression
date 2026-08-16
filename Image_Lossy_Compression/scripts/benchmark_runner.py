import os
import subprocess
import re
import csv
import time
import sys
from PIL import Image

# ==============================================================================
# Path Resolution and Validation
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INNER_DIR = os.path.dirname(SCRIPT_DIR)
BASE_DIR = os.path.dirname(INNER_DIR)
BUILD_DIR = os.path.join(BASE_DIR, "build", "Release")
WORK_DIR = os.path.join(BASE_DIR, "build")

OMP_EXE = os.path.join(BUILD_DIR, "compress_omp.exe")
CUDA_EXE = os.path.join(BUILD_DIR, "compress_cuda.exe")
MPI_EXE = "mpiexec"  # MS-MPI executable launcher
MPI_TARGET = os.path.join(BUILD_DIR, "compress_mpi.exe")
DECODER_EXE = os.path.join(BUILD_DIR, "decoder.exe")

OUTPUT_CSV = "hpc_benchmark_results.csv"

# Concurrency scaling gradients for testing
OMP_THREADS_TEST = [1, 2, 4, 8, 16]
MPI_RANKS_TEST = [1, 2, 4, 8]

# ==============================================================================
# Log Parsing Logic (Unified Single-Line Parser)
# ==============================================================================

def parse_output(output, arch, cores):
    """
    Parses standard console output from C++ compression executables using regular expressions.
    """
    results = []
    pattern = re.compile(r"Processed:\s+(.*?)\s+\|\s+.*?Compute Time:\s+([\d\.]+)\s+s\s+\|\s+(?:Throughput:\s+([\d\.]+)\s+MP/s\s+\|\s+)?Compression Ratio.*?:\s+([\d\.]+)x?")
    
    for match in pattern.finditer(output):
        filename = match.group(1).strip()
        compute_time = match.group(2)
        throughput = match.group(3) if match.group(3) else "N/A"
        c_ratio = match.group(4)
        
        results.append({
            "Architecture": arch,
            "Cores/Threads": cores,
            "Filename": filename,     
            "Compression Time (s)": compute_time,
            "Throughput (MP/s)": throughput,
            "Compression Ratio": c_ratio
        })
        
    if not results and "Processed" in output:
        print(f"    [WARNING] Found output but failed to parse. Raw string:\n{output}")
        
    return results

# ==============================================================================
# Execution Drivers
# ==============================================================================

def run_architecture_tests(arch_name, cores_list, run_type, in_dir, out_dir, q_factor=15):
    """
    Executes the specified architecture executable across a list of core configurations.
    """

    # in_dir = "../Image_Lossy_Compression/input_images"
    # out_dir = "../Image_Lossy_Compression/output_images"
    q_str = str(q_factor)

    all_results = []
    print(f"\n[+] Starting {arch_name} Benchmarks...")
    
    for cores in cores_list:
        if run_type == "omp":
            print(f"    -> Running with OMP_NUM_THREADS = {cores}")
            os.environ["OMP_NUM_THREADS"] = str(cores)
            cmd = [OMP_EXE, in_dir, out_dir, q_str]
        elif run_type == "mpi":
            print(f"    -> Running with mpiexec -n {cores}")
            cmd = [MPI_EXE, "-n", str(cores), os.path.join("Release", "compress_mpi.exe"), in_dir, out_dir, q_str]
        elif run_type == "cuda":
            print("    -> Running CUDA GPU Baseline")
            cmd = [CUDA_EXE, in_dir, out_dir, q_str]
        else:
            break

        result = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK_DIR)
        
        if result.returncode != 0:
            print(f"    [!] Error running {arch_name} (Cores/Ranks={cores}):\n{result.stderr}")
            continue
            
        parsed = parse_output(result.stdout, arch_name, cores)
        all_results.extend(parsed)
        time.sleep(1) 
        
    return all_results

# ==============================================================================
# Workflow Orchestration: Scalability Benchmark Pipeline
# ==============================================================================

def run_scaling_benchmark(omp_threads_list, mpi_ranks_list, output_csv):
    """
    Executes a fully automated scalability benchmarking pipeline:
    1. Accepts hardware concurrency gradients as execution parameters.
    2. Orchestrates multi-architecture test drivers (OpenMP, CUDA, MPI).
    3. Automatically resolves serial baselines and calculates Speedup & Parallel Efficiency.
    4. Serializes structured telemetry data into a CSV export file.
    """
    # --- 1. Execute Benchmarks Across Architectures ---
    results_omp  = run_architecture_tests("OpenMP", omp_threads_list, "omp")
    results_cuda = run_architecture_tests("CUDA", ["GPU"], "cuda")
    results_mpi  = run_architecture_tests("MPI", mpi_ranks_list, "mpi")
    
    final_results = results_omp + results_cuda + results_mpi
    
    if not final_results:
        print("\n[FAILED] No data was collected. Please check your console output.")
        return

    # --- 2. Extract Serial Baseline Execution Times (T_serial) ---
    baselines = {}
    for r in final_results:
        if r["Architecture"] == "OpenMP" and str(r["Cores/Threads"]) == "1":
            baselines[r["Filename"]] = float(r["Compression Time (s)"])
            
    # --- 3. Compute Advanced HPC Scaling Metrics (Speedup & Efficiency) ---
    for r in final_results:
        filename = r["Filename"]
        t_par = float(r["Compression Time (s)"])
        cores = r["Cores/Threads"]
        
        if filename in baselines:
            t_ser = baselines[filename]
            speedup = t_ser / t_par if t_par > 0 else 0
            r["Speedup"] = f"{speedup:.4f}"
            
            if cores == "GPU":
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

    # ==========================================================================
    # --- 4. Execute Decoder & Merge Quantitative Fidelity Metrics (PSNR/SSIM) ---
    # ==========================================================================
    # Note: Target directories must strictly align with the C++ execution environment layout.
    in_dir = "../Image_Lossy_Compression/input_images"
    comp_dir = "../Image_Lossy_Compression/output_images"
    val_dir = "../Image_Lossy_Compression/validation_images"
    
    metrics_map = run_decoder(in_dir, comp_dir, val_dir)
    
    # Map fidelity metrics back to matching telemetry records via filename correlation.
    arch_suffix_map = {"OpenMP": "_omp", "CUDA": "_cuda", "MPI": "_mpi"}
    
    for r in final_results:
        # Construct the compressed file name, e.g., img1_8k_omp.myjpeg
        base_name = os.path.splitext(r["Filename"])[0]
        arch = r["Architecture"]
        target_myjpeg = f"{base_name}{arch_suffix_map[arch]}.myjpeg"
        
        if target_myjpeg in metrics_map:
            r["PSNR (dB)"] = metrics_map[target_myjpeg]["PSNR (dB)"]
            r["SSIM"] = metrics_map[target_myjpeg]["SSIM"]
        else:
            r["PSNR (dB)"] = "N/A"
            r["SSIM"] = "N/A"

    # ==========================================================================
    # --- 4. Export Results to CSV (Include PSNR and SSIM Headers) ---
    # ==========================================================================
    keys = [
        "Architecture", "Cores/Threads", "Filename", 
        "Compression Time (s)", "Throughput (MP/s)", 
        "Compression Ratio", "Speedup", "Efficiency (%)",
        "PSNR (dB)", "SSIM"
    ]
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(final_results)
        
    print(f"\n[SUCCESS] Scalability benchmarking complete! Results saved to {output_csv}")

def generate_cropped_dataset(source_image_path):
    resolutions = {
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "1440p": (2560, 1440),
        "4K": (3840, 2160)
    }
    
    img = Image.open(source_image_path)
    img_w, img_h = img.size
    print(f"Loaded source image: {source_image_path} ({img_w}x{img_h})")
    
    base_name = os.path.splitext(os.path.basename(source_image_path))[0]
    output_dir = os.path.dirname(source_image_path)
    
    for name, (target_w, target_h) in resolutions.items():
        if target_w > img_w or target_h > img_h:
            print(f"[!] Warning: Source image too small for {name} ({target_w}x{target_h}). Skipping.")
            continue
            
        left = (img_w - target_w) / 2
        top = (img_h - target_h) / 2
        right = (img_w + target_w) / 2
        bottom = (img_h + target_h) / 2
        
        cropped_img = img.crop((left, top, right, bottom))
        output_path = os.path.join(output_dir, f"{base_name}_{name}.png")
        cropped_img.save(output_path)
        print(f"[+] Saved perfectly unadulterated {name} crop to: {output_path}")

# ==============================================================================
# Quality Evaluation Driver (Decoder)
# ==============================================================================

def run_decoder(input_dir, compressed_dir, output_dir):
    """
    Executes the decompression and quantitative quality evaluation utility,
    parsing and returning PSNR and SSIM fidelity metrics.
    
    Returns:
        dict: A mapping where keys are .myjpeg filenames and values are dictionaries
              containing 'PSNR (dB)' and 'SSIM'.
    """
    print("\n[+] Starting Universal Image Decoder & Quality Evaluation (PSNR/SSIM)...")
    
    cmd = [DECODER_EXE, input_dir, compressed_dir, output_dir]

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK_DIR)
    
    if result.returncode != 0:
        print(f"    [!] Error running Decoder:\n{result.stderr}")
        return {}

    # Parse stdout telemetry (e.g., kodim04_omp.myjpeg | PSNR: 35.12 dB | SSIM: 0.9812)
    metrics_map = {}
    pattern = re.compile(r"^(.*?\.myjpeg)\s+\|\s+PSNR:\s+([\d\.]+)\s+dB\s+\|\s+SSIM:\s+([\d\.]+)", re.MULTILINE)
    
    for match in pattern.finditer(result.stdout):
        comp_filename = match.group(1).strip()
        psnr = match.group(2)
        ssim = match.group(3)
        metrics_map[comp_filename] = {"PSNR (dB)": psnr, "SSIM": ssim}
        
    print(f"    -> Successfully evaluated {len(metrics_map)} compressed artifacts.")
    return metrics_map

# ==============================================================================
# Single Image Profiling Pipeline
# ==============================================================================

def run_single_image_benchmark(q_factor=15):
    """
    Executes an isolated, high-performance profiling pipeline on image artifacts.
    Dynamically maps resolution and baseline execution time per file.
    
    Args:
        q_factor (int): Compression quality factor [1-100]. Defaults to 15.
    """
    print("\n" + "="*50)
    print(" >>> INITIATING IMAGE PROFILING <<<")
    print("="*50)

    # --- 1. Workspace Configuration & Validation ---
    in_dir = os.path.join(BASE_DIR, "Image_Lossy_Compression", "input_images", "test_single_image")
    comp_dir = os.path.join(BASE_DIR, "Image_Lossy_Compression", "output_images", "test_single_image")
    val_dir = os.path.join(BASE_DIR, "Image_Lossy_Compression", "validation_images", "test_single_image")

    if not os.path.exists(in_dir):
        print(f"[FATAL ERROR] Input directory missing: {in_dir}")
        return

    # --- 2. Metadata Extraction (Dynamic Resolution Mapping) ---
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    image_files = [f for f in os.listdir(in_dir) if f.lower().endswith(valid_exts)]

    if not image_files:
        print(f"[FATAL ERROR] No valid image artifacts found in {in_dir}.")
        return

    resolution_map = {}
    for img_name in image_files:
        try:
            with Image.open(os.path.join(in_dir, img_name)) as img:
                resolution_map[img_name] = f"{img.width}x{img.height}"
        except Exception as e:
            resolution_map[img_name] = "Unknown"
            print(f"[WARNING] Failed to extract metadata for {img_name}: {e}")
    
    print(f"[+] Successfully mapped resolutions for {len(resolution_map)} images.")

    # --- 3. Hardware Scaling Configurations ---
    baseline_core = [1]        # Strict serial execution for Amdahl's Law baseline
    omp_max_core  = [16]       # Saturates all logical CPU cores
    mpi_max_core  = [8]        # Restricted to physical cores
    
    # --- 4. Distributed Compression Benchmarking ---
    res_baseline = run_architecture_tests("OpenMP", baseline_core, "omp", in_dir, comp_dir, q_factor)
    res_omp      = run_architecture_tests("OpenMP", omp_max_core, "omp", in_dir, comp_dir, q_factor)
    res_cuda     = run_architecture_tests("CUDA", ["GPU"], "cuda", in_dir, comp_dir, q_factor)
    res_mpi      = run_architecture_tests("MPI", mpi_max_core, "mpi", in_dir, comp_dir, q_factor)
    
    final_results = res_baseline + res_omp + res_cuda + res_mpi
    
    if not final_results:
        print("[!] Telemetry collection failed. Aborting pipeline.")
        return

    # --- 5. Quantitative Fidelity Evaluation ---
    metrics_map = run_decoder(in_dir, comp_dir, val_dir)

    # --- 6. Data Fusion & Scaling Metrics Calculation ---
    baselines = {}
    for r in res_baseline:
        if str(r["Cores/Threads"]) == "1":
            baselines[r["Filename"]] = float(r["Compression Time (s)"])

    arch_suffix_map = {"OpenMP": "_omp", "CUDA": "_cuda", "MPI": "_mpi"}
    
    for r in final_results:
        filename = r["Filename"]
        cores = r["Cores/Threads"]
        t_par = float(r["Compression Time (s)"])

        # Enforce strict filename-based resolution mapping
        r["Resolution"] = resolution_map.get(filename, "Unknown")

        # Extract dedicated baseline execution time via filename correlation and compute speedup
        if filename in baselines:
            t_serial = baselines[filename]
            r["Baseline Time (s)"] = f"{t_serial:.6f}"
            
            speedup = t_serial / t_par if t_par > 0 else 0
            r["Speedup"] = f"{speedup:.4f}"
            
            if cores == "GPU":
                r["Efficiency (%)"] = "N/A"
            else:
                try:
                    c_num = int(cores)
                    efficiency = (speedup / c_num) * 100
                    r["Efficiency (%)"] = f"{efficiency:.2f}%"
                except ValueError:
                    r["Efficiency (%)"] = "N/A"
        else:
            r["Baseline Time (s)"] = "N/A"
            r["Speedup"] = "N/A"
            r["Efficiency (%)"] = "N/A"
                
        # Map quantitative fidelity metrics
        base_name = os.path.splitext(filename)[0]
        arch = r["Architecture"]
        target_myjpeg = f"{base_name}{arch_suffix_map[arch]}.myjpeg"
        
        if target_myjpeg in metrics_map:
            r["PSNR (dB)"] = metrics_map[target_myjpeg]["PSNR (dB)"]
            r["SSIM"] = metrics_map[target_myjpeg]["SSIM"]
        else:
            r["PSNR (dB)"] = "N/A"
            r["SSIM"] = "N/A"

    # --- 7. I/O Serialization (CSV Export) ---
    single_out_csv = "hpc_single_image_results.csv"

    keys = [
        "Architecture", "Cores/Threads", "Filename", "Resolution",
        "Baseline Time (s)", "Compression Time (s)", "Throughput (MP/s)",
        "Compression Ratio", "Speedup", "Efficiency (%)",
        "PSNR (dB)", "SSIM"
    ]
    
    with open(single_out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(final_results)
        
    print(f"\n[SUCCESS] Profiling complete! Artifacts serialized to {single_out_csv}")

# ==============================================================================
# Main Pipeline Execution
# ==============================================================================

if __name__ == "__main__":
    print(f"[DEBUG] Target Build Directory: {BUILD_DIR}")

    if not os.path.exists(OMP_EXE):
        print(f"\n[FATAL ERROR] Executable not found: {OMP_EXE}")
        print("Please check your CMake build path or recompile the project.")
        sys.exit(1)

    print("=" * 60)
    print(" HPC Image Compression - Automated Benchmarking Pipeline")
    print("=" * 60)

    # omp_scaling_gradients = [1, 2, 4, 8, 16]
    # mpi_scaling_gradients = [1, 2, 4, 8]
    
    # run_scaling_benchmark(omp_scaling_gradients, mpi_scaling_gradients, OUTPUT_CSV)

    # in_dir = os.path.join(BASE_DIR, "Image_Lossy_Compression", "input_images", "test_single_image")
    # print(in_dir)
    run_single_image_benchmark(q_factor=15)