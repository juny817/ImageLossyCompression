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
    pattern = re.compile(r"Processed:\s+(.*?)\s+\|\s+.*?Compute Time:\s+([\d\.]+)\s+s\s+\|\s+Compression Ratio.*?:\s+([\d\.]+)x?")
    
    for match in pattern.finditer(output):
        filename = match.group(1).strip()
        compute_time = match.group(2)
        c_ratio = match.group(3)
        
        results.append({
            "Architecture": arch,
            "Cores/Threads": cores,
            "Filename": filename,
            "T_Parallel (s)": compute_time, 
            "T_Serial (s)": 0.0,            
            "T_Total (s)": compute_time,
            "C-Ratio": c_ratio
        })
        
    if not results and "Processed" in output:
        print(f"    [WARNING] Found output but failed to parse. Raw string:\n{output}")
        
    return results

# ==============================================================================
# Execution Drivers
# ==============================================================================

def run_omp_tests():
    all_results = []
    print("\n[+] Starting OpenMP Strong Scaling Tests...")
    for threads in OMP_THREADS_TEST:
        print(f"    -> Running with OMP_NUM_THREADS = {threads}")
        os.environ["OMP_NUM_THREADS"] = str(threads)
        
        result = subprocess.run([OMP_EXE], capture_output=True, text=True, cwd=WORK_DIR)
        if result.returncode != 0:
            print(f"    [!] Error running OpenMP: {result.stderr}")
            continue
            
        parsed = parse_output(result.stdout, "OpenMP", threads)
        all_results.extend(parsed)
        time.sleep(1)
    return all_results

def run_cuda_tests():
    print("\n[+] Starting CUDA Baseline Test...")
    result = subprocess.run([CUDA_EXE], capture_output=True, text=True, cwd=WORK_DIR)
    
    if result.returncode != 0:
        print(f"    [!] Error running CUDA: {result.stderr}")
        return []
        
    return parse_output(result.stdout, "CUDA", "GPU")

def run_mpi_tests():
    all_results = []
    print("\n[+] Starting MPI Distributed Scaling Tests...")
    for ranks in MPI_RANKS_TEST:
        print(f"    -> Running with mpiexec -n {ranks}")
        
        cmd = [MPI_EXE, "-n", str(ranks), os.path.join("Release", "compress_mpi.exe")]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK_DIR)
        
        if result.returncode != 0:
            print(f"    [!] Error running MPI: {result.stderr}")
            continue
            
        parsed = parse_output(result.stdout, "MPI", ranks)
        all_results.extend(parsed)
        time.sleep(1)
    return all_results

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
# Main Pipeline Execution
# ==============================================================================

if __name__ == "__main__":
    print(f"[DEBUG] Target Build Directory: {BUILD_DIR}")

    # Defensive validation: ensure executables exist before running pipeline
    if not os.path.exists(OMP_EXE):
        print(f"\n[FATAL ERROR] Executable not found: {OMP_EXE}")
        print("Please check your CMake build path or recompile the project.")
        sys.exit(1)

    print("=" * 60)
    print(" HPC Image Compression - Automated Benchmarking Pipeline")
    print("=" * 60)

    # Optional dataset generation utility (uncomment if raw cropping is needed)
    # generate_cropped_dataset(r"D:\VisualStudioProjects\PDC_Assignment\Image_Lossy_Compression\input_images\img1_8k.jpg")

    # Execute test drivers across all architectures
    results_omp = run_omp_tests()
    results_cuda = run_cuda_tests()
    results_mpi = run_mpi_tests()
    
    final_results = results_omp + results_cuda + results_mpi
    
   # Export structured results to CSV
    if final_results:
        keys = ["Architecture", "Cores/Threads", "Filename", "T_Parallel (s)", "T_Serial (s)", "T_Total (s)", "C-Ratio"]
        
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(final_results)
            
        print(f"\n[SUCCESS] Benchmarking complete! Results saved to {OUTPUT_CSV}")
    else:
        print("\n[FAILED] No data was collected. Please check your console output.")