"""
@file plot_throughput.py
@brief Generates a publication-grade Line Chart for End-to-End Throughput.

Technical Details:
- Parses the End-to-End pipeline telemetry from 'test_single_image_results.csv'.
- Maps structural throughput (Megapixels per Second, MP/s) across exponentially scaling workloads.
- Features Anti-Collision Compass Clustering for overlapping data points.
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

def generate_throughput_chart(csv_path="results/test_single_image_results.csv", output_dir="graphs"):
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Telemetry dataset not found at '{csv_path}'.")
        return

    # --- 1. Data Cleaning ---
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

    # Updated to strict 10-resolution gradient
    res_order = ['480p', '720p', '1080p', '1440p', '1800p', '4K', '5K', '6K', '7K', '8K']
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
    print("[*] Rendering Throughput Line Chart...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 7))
    
    # Create Line Chart
    ax = sns.lineplot(
        data=df, 
        x='Resolution', 
        y='Throughput (MP/s)', 
        hue='Config',
        hue_order=arch_order,
        palette=palette,
        marker='o', 
        markersize=9, 
        linewidth=2.5,
        err_style=None,
        zorder=3
    )
    
    # --- 4. Smart Annotation Engine (Anti-Collision Compass Clustering) ---
    ymax = df['Throughput (MP/s)'].max()
    if np.isnan(ymax) or ymax == 0: ymax = 100.0
    
    # Define closeness threshold (7% of dynamic Y-axis range)
    collision_threshold = ymax * 0.07 

    res_to_x = {res: i for i, res in enumerate(res_order)}

    for res in res_order:
        x_idx = res_to_x.get(res)
        sub_df = df[df['Resolution'] == res].dropna(subset=['Throughput (MP/s)'])
        if sub_df.empty: continue
        
        # Sort descending to predictably cluster close points
        sub_df = sub_df.sort_values(by='Throughput (MP/s)', ascending=False)
        
        clusters = []
        for _, row in sub_df.iterrows():
            val = row['Throughput (MP/s)']
            if clusters and abs(clusters[-1][-1]['Throughput (MP/s)'] - val) < collision_threshold:
                clusters[-1].append(row)
            else:
                clusters.append([row])
        
        # Compass Scattering Matrix: (x_offset, y_offset, ha, va)
        compass = [
            (0, 8, 'center', 'bottom'),   # North
            (0, -10, 'center', 'top'),    # South
            (12, 0, 'left', 'center'),    # East
            (-12, 0, 'right', 'center')   # West
        ]
        
        for cluster in clusters:
            for i, row in enumerate(cluster):
                val = row['Throughput (MP/s)']
                config = row['Config']
                
                if val > 1.0: # Filter out anomalous zero/tiny values
                    px, py, pha, pva = compass[i % 4]
                    
                    ax.annotate(
                        f"{val:.1f}", 
                        (x_idx, val), 
                        ha=pha, va=pva, 
                        fontsize=9, fontweight='bold', color=palette[config],
                        xytext=(px, py), textcoords='offset points'
                    )

    # --- 5. Axis Embellishments & Metadata ---
    plt.title('Computational Throughput across HPC Architectures', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Image Resolution (Increasing Workload)', fontsize=13, fontweight='bold', labelpad=15)
    plt.ylabel('Throughput (Megapixels / Second)', fontsize=13, fontweight='bold', labelpad=15)
    
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=11)
    
    # Expand Y-axis ceiling and floor cleanly
    plt.ylim(- (ymax * 0.05), ymax * 1.20)
    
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
    out_filename = os.path.join(output_dir, "architectural_throughput_comparison_line.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] Throughput line chart successfully serialized to: {out_filename}")

if __name__ == "__main__":
    generate_throughput_chart()