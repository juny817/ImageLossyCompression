"""
@file plot_3tier_charts.py
@brief Generates isolated architectural comparison Line Charts for each telemetry tier.

Technical Details:
- Decouples the 3-Tier Profiling data into 4 distinct High-Resolution Line Charts:
  1. Total Execution Time
  2. Kernel Execution Time (DCT & Quantization)
  3. RLE Execution Time (Serial encoding)
  4. Communication Time (PCIe/IPC overhead)
- Utilizes Seaborn's lineplot to visualize scaling trends across exponentially increasing workloads.
- Replaces patch-based annotations with coordinate-based rendering for precise data labeling.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def extract_resolution(filename):
    """Parses standard resolution nomenclature from the artifact filename."""
    name = str(filename).lower()
    if '480p' in name: return '480p'
    if '720p' in name: return '720p'
    if '1080p' in name: return '1080p'
    if '1440p' in name: return '1440p'
    if '1800p' in name: return '1800p'
    if '4k' in name: return '4K'
    if '5k' in name: return '5K'
    if '6k' in name: return '6K'
    if '7k' in name: return '7K'
    if '8k' in name: return '8K'
    return 'Unknown'

def generate_decoupled_charts(csv_path="results/test_single_image_results.csv"):
    # Ensure the output directory exists
    os.makedirs("graphs", exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Telemetry dataset not found at '{csv_path}'.")
        return

    # --- 1. Data Cleaning & Unit Conversion (Seconds to Milliseconds) ---
    df['Total_ms']  = pd.to_numeric(df['Total Time (s)'], errors='coerce') * 1000
    df['Kernel_ms'] = pd.to_numeric(df['Kernel Time (s)'], errors='coerce') * 1000
    df['RLE_ms']    = pd.to_numeric(df['RLE Time (s)'], errors='coerce') * 1000
    df['Comm_ms']   = pd.to_numeric(df['Comm Time (s)'], errors='coerce') * 1000

    df['Resolution'] = df['Filename'].apply(extract_resolution)

    # --- 2. Taxonomy & Categorical Ordering ---
    def get_config_label(row):
        arch = row['Architecture']
        cores = str(row['Cores/Threads'])
        if arch == 'Serial': return 'Baseline (1-Core)'
        elif arch == 'OpenMP': return f'OpenMP ({cores} Threads)'
        elif arch == 'CUDA': return 'CUDA (GPU)'
        elif arch == 'MPI': return f'MPI ({cores} Ranks)'
        return arch

    df['Config'] = df.apply(get_config_label, axis=1)

    # Enforce strict X-axis and Hue ordering for academic consistency
    res_order = ['480p', '720p', '1080p', '1440p', '1800p', '4K', '5K', '6K', '7K', '8K']
    arch_order = [
        'Baseline (1-Core)', 
        'OpenMP (16 Threads)', 
        'CUDA (GPU)', 
        'MPI (8 Ranks)'
    ]
    
    df['Resolution'] = pd.Categorical(df['Resolution'], categories=res_order, ordered=True)
    
    # Custom color palette mapping for architectural consistency across all 4 charts
    palette = {
        'Baseline (1-Core)': '#7f8c8d',     # Grey
        'OpenMP (16 Threads)': '#2980b9',   # Blue
        'CUDA (GPU)': '#27ae60',            # Green
        'MPI (8 Ranks)': '#c0392b'          # Red
    }

    # --- 3. Plotting Configuration Matrix ---
    metrics_config = [
        ("Total_ms", "Compression Total Execution Time", "Total Time (ms)", "graphs/chart_1_total_time.png"),
        ("Kernel_ms", "Kernel Time ($T_{kernel}$): DCT & Quantization", "Kernel Time (ms)", "graphs/chart_2_kernel_time.png"),
        ("RLE_ms", "RLE Time ($T_{rle}$): Encoding", "RLE Time (ms)", "graphs/chart_3_rle_time.png"),
        ("Comm_ms", "Communication Time ($T_{comm}$): PCIe / IPC Transfer", "Communication Time (ms)", "graphs/chart_4_comm_time.png")
    ]

    # --- 4. Iterative Chart Generation ---
    sns.set_theme(style="whitegrid")
    
    # Create a mapping from Resolution string to its X-axis integer index for annotations
    res_to_x = {res: i for i, res in enumerate(res_order)}

    for col_name, title, y_label, out_filename in metrics_config:
        print(f"[*] Rendering {title}...")
        
        plt.figure(figsize=(14, 7))
        
        # Create Line Chart with markers
        ax = sns.lineplot(
            data=df, 
            x='Resolution', 
            y=col_name, 
            hue='Config',
            hue_order=arch_order,
            palette=palette,
            marker='o',        # Add circles at data points
            markersize=9,      # Size of the markers
            linewidth=2.5,     # Thickness of the lines
            err_style=None     # Disable error bands if multiple runs exist
        )
        
        # =====================================================================
        # Smart Annotation Engine (Anti-Collision Compass Clustering)
        # =====================================================================
        ymax = df[col_name].max()
        if np.isnan(ymax) or ymax == 0: ymax = 1.0
        
        # Define closeness threshold (6% of dynamic Y-axis range)
        collision_threshold = ymax * 0.06 

        for res in res_order:
            x_idx = res_to_x.get(res)
            sub_df = df[df['Resolution'] == res].dropna(subset=[col_name])
            if sub_df.empty: continue
            
            # Sort descending to predictably cluster close points
            sub_df = sub_df.sort_values(by=col_name, ascending=False)
            
            clusters = []
            for _, row in sub_df.iterrows():
                val = row[col_name]
                if val <= 0.01: continue # Ignore near-zero visual noise
                
                # If close to the last added point in the current cluster, join the cluster
                if clusters and abs(clusters[-1][-1][col_name] - val) < collision_threshold:
                    clusters[-1].append(row)
                else:
                    # Create a new isolated cluster
                    clusters.append([row])
            
            # Compass Scattering Matrix: (x_offset, y_offset, ha, va)
            # 0: North (Up), 1: South (Down), 2: East (Right), 3: West (Left)
            compass = [
                (0, 8, 'center', 'bottom'),
                (0, -10, 'center', 'top'),
                (12, 0, 'left', 'center'),
                (-12, 0, 'right', 'center')
            ]
            
            for cluster in clusters:
                for i, row in enumerate(cluster):
                    val = row[col_name]
                    config = row['Config']
                    
                    # Cycle through the compass directions for overlapping points
                    px, py, pha, pva = compass[i % 4]
                    
                    ax.annotate(
                        f"{val:.1f}", 
                        (x_idx, val), 
                        ha=pha, va=pva, 
                        fontsize=9, fontweight='bold', color=palette[config],
                        xytext=(px, py), textcoords='offset points'
                    )

        # Axis Embellishments
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Image Resolution (Increasing Workload)', fontsize=13, fontweight='bold', labelpad=15)
        plt.ylabel(y_label, fontsize=13, fontweight='bold', labelpad=15)
        
        plt.xticks(fontsize=12, fontweight='bold')
        plt.yticks(fontsize=11)
        
        # Expand Y-axis ceiling by 15% to prevent text annotations from clipping at the top
        ymax = df[col_name].max()
        if not np.isnan(ymax):
            plt.ylim(- (ymax * 0.02), ymax * 1.15)
        
        plt.legend(
            title='Architecture', 
            title_fontsize=12, 
            fontsize=11, 
            loc='upper left', 
            bbox_to_anchor=(1.02, 1), 
            frameon=True, 
            shadow=True
        )
        plt.tight_layout()
        
        # Serialize and close figure buffer
        plt.savefig(out_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    -> Successfully saved to: {out_filename}")

    print("\n[SUCCESS] All 4 decoupled line charts have been generated.")

if __name__ == "__main__":
    generate_decoupled_charts()