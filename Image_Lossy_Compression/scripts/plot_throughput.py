"""
@file plot_throughput.py
@brief Generates a publication-grade Grouped Bar Chart for End-to-End Throughput.

Technical Details:
- Parses the End-to-End pipeline telemetry from 'test_single_image_results.csv'.
- Maps structural throughput (Megapixels per Second, MP/s) across scaling resolutions.
- Automatically handles directory creation (graphs/) and vector serialization.
- Higher is better: Highlights OpenMP's dominance in memory-bound computing.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def extract_resolution(filename):
    """Parses standard resolution nomenclature from the artifact filename."""
    name = str(filename).lower()
    if '720p' in name: return '720p'
    if '1080p' in name: return '1080p'
    if '1440p' in name: return '1440p'
    if '4k' in name: return '4K'
    if '8k' in name: return '8K'
    return 'Unknown'

def generate_throughput_chart(csv_path="results/test_single_image_results.csv", output_dir="graphs"):
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Telemetry dataset not found at '{csv_path}'.")
        return

    # --- 1. Data Cleaning ---
    # Ensure Throughput is numeric for plotting
    df['Throughput (MP/s)'] = pd.to_numeric(df['Throughput (MP/s)'], errors='coerce')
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
    res_order = ['720p', '1080p', '1440p', '4K', '8K']
    arch_order = [
        'Baseline (1-Core)', 
        'OpenMP (16 Threads)', 
        'CUDA (GPU)', 
        'MPI (8 Ranks)'
    ]
    
    df['Resolution'] = pd.Categorical(df['Resolution'], categories=res_order, ordered=True)
    
    # Custom color palette mapping for architectural consistency
    palette = {
        'Baseline (1-Core)': '#7f8c8d',     # Grey
        'OpenMP (16 Threads)': '#2980b9',   # Blue
        'CUDA (GPU)': '#27ae60',            # Green
        'MPI (8 Ranks)': '#c0392b'          # Red
    }

    # --- 3. Plotting Execution ---
    print("[*] Rendering Throughput Grouped Bar Chart...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 7))
    
    # Create grouped bar chart
    ax = sns.barplot(
        data=df, 
        x='Resolution', 
        y='Throughput (MP/s)', 
        hue='Config',
        hue_order=arch_order,
        palette=palette,
        edgecolor='black',
        linewidth=1
    )
    
    # --- 4. Smart Annotation Engine ---
    # Add numerical values on top of each bar for rigor
    for p in ax.patches:
        val = p.get_height()
        if not np.isnan(val) and val > 1.0: # Filter out anomalous zero/tiny values
            ax.annotate(
                f"{val:.1f}", 
                (p.get_x() + p.get_width() / 2., val), 
                ha='center', va='bottom', 
                fontsize=9, fontweight='bold', color='#2c3e50',
                xytext=(0, 4), textcoords='offset points', rotation=45
            )

    # --- 5. Axis Embellishments & Metadata ---
    plt.title('Computational Throughput across HPC Architectures', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Image Resolution', fontsize=13, fontweight='bold', labelpad=15)
    plt.ylabel('Throughput (Megapixels / Second)', fontsize=13, fontweight='bold', labelpad=15)
    
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=11)
    
    # Expand Y-axis ceiling by 15% to prevent the 45-degree text annotations from clipping
    ymax = df['Throughput (MP/s)'].max()
    plt.ylim(0, ymax * 1.20)
    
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
    
    # --- 6. Serialization ---
    out_filename = os.path.join(output_dir, "architectural_throughput_comparison.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] Throughput chart successfully serialized to: {out_filename}")

if __name__ == "__main__":
    generate_throughput_chart()