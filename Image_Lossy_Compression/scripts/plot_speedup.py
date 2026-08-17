"""
@file plot_speedup.py
@brief Generates a publication-grade Grouped Bar Chart for Execution Speedup.

Technical Details:
- Parses Amdahl's Law Speedup metrics from 'test_single_image_results.csv'.
- Maps acceleration ratios (Speedup = T_serial / T_parallel) across scaling resolutions.
- Injects a critical Y=1.0 Reference Line to instantly visualize Parallel Slowdown.
- Formats numerical annotations with an 'x' suffix (e.g., 8.15x) for academic rigor.
- Repositions the legend strictly outside the plotting area to prevent data occlusion.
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

def generate_speedup_chart(csv_path="results/test_single_image_results.csv", output_dir="graphs"):
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Telemetry dataset not found at '{csv_path}'.")
        return

    # --- 1. Data Cleaning ---
    df['Speedup'] = pd.to_numeric(df['Speedup'], errors='coerce')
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

    res_order = ['720p', '1080p', '1440p', '4K', '8K']
    arch_order = [
        'Baseline (1-Core)', 
        'OpenMP (16 Threads)', 
        'CUDA (GPU)', 
        'MPI (8 Ranks)'
    ]
    
    df['Resolution'] = pd.Categorical(df['Resolution'], categories=res_order, ordered=True)
    
    # Custom color palette mapping
    palette = {
        'Baseline (1-Core)': '#7f8c8d',     # Grey
        'OpenMP (16 Threads)': '#2980b9',   # Blue
        'CUDA (GPU)': '#27ae60',            # Green
        'MPI (8 Ranks)': '#c0392b'          # Red
    }

    # --- 3. Plotting Execution ---
    print("[*] Rendering Speedup Grouped Bar Chart...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 7))
    
    # Create grouped bar chart
    ax = sns.barplot(
        data=df, 
        x='Resolution', 
        y='Speedup', 
        hue='Config',
        hue_order=arch_order,
        palette=palette,
        edgecolor='black',
        linewidth=1,
        zorder=3 # Ensures bars are drawn above the grid lines
    )
    
    # =========================================================================
    # CRITICAL ACADEMIC ADDITION: Amdahl's Law Y=1.0 Baseline
    # =========================================================================
    ax.axhline(1.0, color='#c0392b', linestyle='--', linewidth=2, zorder=2, alpha=0.8)
    ax.text(-0.4, 1.05, "T_serial Baseline (1.0x)", color='#c0392b', fontweight='bold', fontsize=10)

    # --- 4. Smart Annotation Engine ---
    for p in ax.patches:
        val = p.get_height()
        # Annotate if valid (even if < 1.0, to explicitly show the MPI slowdown)
        if not np.isnan(val) and val > 0.01:
            ax.annotate(
                f"{val:.2f}x", 
                (p.get_x() + p.get_width() / 2., val), 
                ha='center', va='bottom', 
                fontsize=9, fontweight='bold', color='#2c3e50',
                xytext=(0, 4), textcoords='offset points', rotation=45
            )

    # --- 5. Axis Embellishments & Metadata ---
    plt.title('Absolute Acceleration (Speedup) vs. Serial Baseline', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Image Resolution', fontsize=13, fontweight='bold', labelpad=15)
    plt.ylabel('Speedup Factor ($T_{serial} / T_{parallel}$)', fontsize=13, fontweight='bold', labelpad=15)
    
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=11)
    
    # Expand Y-axis ceiling by 15% to prevent the 45-degree text annotations from clipping
    ymax = df['Speedup'].max()
    plt.ylim(0, ymax * 1.20)
    
    # Position the legend safely outside the right boundary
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
    out_filename = os.path.join(output_dir, "architectural_speedup_comparison.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] Speedup chart successfully serialized to: {out_filename}")

if __name__ == "__main__":
    generate_speedup_chart()