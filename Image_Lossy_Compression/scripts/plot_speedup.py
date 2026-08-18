"""
@file plot_speedup.py
@brief Generates a publication-grade Line Chart for Execution Speedup.

Technical Details:
- Parses Amdahl's Law Speedup metrics from 'test_single_image_results.csv'.
- Maps acceleration ratios (Speedup = T_serial / T_parallel) across exponentially scaling workloads.
- Injects a critical Y=1.0 Reference Line to instantly visualize Parallel Slowdown.
- Formats numerical annotations with an 'x' suffix (e.g., 8.15x) for academic rigor.
- Features Anti-Collision Compass Clustering for overlapping data points.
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

    # Updated to strict 10-resolution gradient
    res_order = ['480p', '720p', '1080p', '1440p', '1800p', '4K', '5K', '6K', '7K', '8K']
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
    print("[*] Rendering Speedup Line Chart...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 7))
    
    # Create Line Chart
    ax = sns.lineplot(
        data=df, 
        x='Resolution', 
        y='Speedup', 
        hue='Config',
        hue_order=arch_order,
        palette=palette,
        marker='o', 
        markersize=9, 
        linewidth=2.5,
        err_style=None,
        zorder=3
    )
    
    # =========================================================================
    # CRITICAL ACADEMIC ADDITION: Amdahl's Law Y=1.0 Baseline
    # =========================================================================
    ax.axhline(1.0, color='#c0392b', linestyle='--', linewidth=2, zorder=2, alpha=0.8)
    ax.text(-0.2, 1.1, "T_serial Baseline (1.0x)", color='#c0392b', fontweight='bold', fontsize=10)

    # --- 4. Smart Annotation Engine (Anti-Collision Compass Clustering) ---
    ymax = df['Speedup'].max()
    if np.isnan(ymax) or ymax == 0: ymax = 10.0
    
    # Define closeness threshold (7% of dynamic Y-axis range)
    collision_threshold = ymax * 0.07 

    # Mapping categorical resolution to numeric X-coordinate for annotations
    res_to_x = {res: i for i, res in enumerate(res_order)}

    for res in res_order:
        x_idx = res_to_x.get(res)
        sub_df = df[df['Resolution'] == res].dropna(subset=['Speedup'])
        if sub_df.empty: continue
        
        # Sort descending to predictably cluster close points
        sub_df = sub_df.sort_values(by='Speedup', ascending=False)
        
        clusters = []
        for _, row in sub_df.iterrows():
            val = row['Speedup']
            
            # If close to the last added point in the current cluster, join the cluster
            if clusters and abs(clusters[-1][-1]['Speedup'] - val) < collision_threshold:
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
                val = row['Speedup']
                config = row['Config']
                
                # Only annotate if valid (even if < 1.0, to explicitly show the MPI slowdown)
                if val > 0.01:
                    px, py, pha, pva = compass[i % 4]
                    
                    ax.annotate(
                        f"{val:.2f}x", 
                        (x_idx, val), 
                        ha=pha, va=pva, 
                        fontsize=9, fontweight='bold', color=palette[config],
                        xytext=(px, py), textcoords='offset points'
                    )

    # --- 5. Axis Embellishments & Metadata ---
    plt.title('Absolute Acceleration (Speedup) vs. Serial Baseline', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Image Resolution (Increasing Workload)', fontsize=13, fontweight='bold', labelpad=15)
    plt.ylabel('Speedup Factor ($T_{serial} / T_{parallel}$)', fontsize=13, fontweight='bold', labelpad=15)
    
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=11)
    
    # Add slight negative margin to Y-axis so points near 0 don't get cut off by the border
    plt.ylim(- (ymax * 0.05), ymax * 1.20)
    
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
    out_filename = os.path.join(output_dir, "architectural_speedup_comparison_line.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] Speedup line chart successfully serialized to: {out_filename}")

if __name__ == "__main__":
    generate_speedup_chart()