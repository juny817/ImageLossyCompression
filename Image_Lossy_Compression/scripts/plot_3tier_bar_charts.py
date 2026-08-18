"""
@file plot_3tier_charts.py
@brief Generates isolated architectural comparison charts for each telemetry tier.

Technical Details:
- Decouples the 3-Tier Profiling data into 4 distinct High-Resolution Grouped Bar Charts:
  1. Total Execution Time
  2. Kernel Execution Time (DCT & Quantization)
  3. RLE Execution Time (Serial encoding)
  4. Communication Time (PCIe/IPC overhead)
- Utilizes Seaborn's grouped bar functionality for clean resolution-vs-architecture mapping.
- Dynamically handles Zero-values (e.g., OpenMP/Serial communication time) gracefully.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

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
    # Define the target configurations for the 4 generated charts
    metrics_config = [
        ("Total_ms", "Compression Total Execution Time", "Total Time (ms)", "graphs/barchart_1_total_time.png"),
        ("Kernel_ms", "Kernel Time ($T_{kernel}$): DCT & Quantization", "Kernel Time (ms)", "graphs/barchart_2_kernel_time.png"),
        ("RLE_ms", "RLE Time ($T_{rle}$): Encoding", "RLE Time (ms)", "graphs/barchart_3_rle_time.png"),
        ("Comm_ms", "Communication Time ($T_{comm}$): PCIe / IPC Transfer", "Communication Time (ms)", "graphs/barchart_4_comm_time.png")
    ]

    # --- 4. Iterative Chart Generation ---
    sns.set_theme(style="whitegrid")

    for col_name, title, y_label, out_filename in metrics_config:
        print(f"[*] Rendering {title}...")
        
        plt.figure(figsize=(14, 7))
        
        # Create grouped bar chart
        ax = sns.barplot(
            data=df, 
            x='Resolution', 
            y=col_name, 
            hue='Config',
            hue_order=arch_order,
            palette=palette,
            edgecolor='black',
            linewidth=1
        )
        
        # Smart Annotation Engine: Add numerical values on top of each bar
        for p in ax.patches:
            val = p.get_height()
            # Only annotate if the value is logically significant (> 0.01 ms)
            if not np.isnan(val) and val > 0.01:
                # Dynamically adjust text position slightly above the bar
                ax.annotate(
                    f"{val:.1f}", 
                    (p.get_x() + p.get_width() / 2., val), 
                    ha='center', va='bottom', 
                    fontsize=9, fontweight='bold', color='#2c3e50',
                    xytext=(0, 4), textcoords='offset points', rotation=45
                )

        # Axis Embellishments
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Image Resolution', fontsize=13, fontweight='bold', labelpad=15)
        plt.ylabel(y_label, fontsize=13, fontweight='bold', labelpad=15)
        
        plt.xticks(fontsize=12, fontweight='bold')
        plt.yticks(fontsize=11)
        
        # Expand Y-axis ceiling by 15% to prevent the 45-degree text annotations from clipping
        ymax = df[col_name].max()
        plt.ylim(0, ymax * 1.15)
        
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

    print("\n[SUCCESS] All 4 decoupled profiling charts have been generated.")

if __name__ == "__main__":
    generate_decoupled_charts()