"""
@file plot_efficiency.py
@brief Generates a publication-grade Strong Scaling Efficiency Line Chart.

Technical Details:
- Filters telemetry for a strictly fixed workload (e.g., 8K Resolution).
- X-axis: Number of processing units (Cores/Threads/Ranks) in powers of 2.
- Y-axis: Parallel Efficiency (%).
- Visualizes the exponential decay of efficiency due to Amdahl's Law and Communication overhead.
- Features Anti-Collision Compass Clustering for overlapping data points at low core counts.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def generate_scaling_efficiency_chart(csv_path="results/scaling_efficiency_results.csv", target_res='8K', output_dir="graphs"):
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Dataset not found at '{csv_path}'. Please run the scaling benchmark first.")
        return

    # --- 1. Data Filtering & Cleaning ---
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
        
    df['Resolution'] = df['Filename'].apply(extract_resolution)
    
    # Isolate data for the specified constant workload (Strong Scaling requirement)
    df = df[df['Resolution'] == target_res].copy()
    
    if df.empty:
        print(f"[FATAL] No data found for resolution '{target_res}'.")
        return

    # Strip '%' and drop non-CPU architectures
    df['Efficiency (%)'] = df['Efficiency (%)'].astype(str).str.replace('%', '').replace('N/A', np.nan)
    df['Efficiency (%)'] = pd.to_numeric(df['Efficiency (%)'], errors='coerce')
    df['Cores'] = pd.to_numeric(df['Cores/Threads'], errors='coerce')
    
    # Drop rows without numeric efficiency or cores (automatically filters CUDA/Serial)
    df = df.dropna(subset=['Efficiency (%)', 'Cores'])

    # --- 2. Plotting Setup ---
    print(f"[*] Rendering Strong Scaling Efficiency Curve for {target_res} Workload...")
    
    sns.set_theme(style="whitegrid", context="paper")
    plt.figure(figsize=(10, 6))
    
    palette = {
        'OpenMP': '#2980b9', # Blue
        'MPI': '#c0392b'     # Red
    }

    # --- 3. Draw Line Chart with Markers ---
    ax = sns.lineplot(
        data=df, 
        x='Cores', 
        y='Efficiency (%)', 
        hue='Architecture',
        palette=palette,
        marker='o', 
        markersize=10, 
        linewidth=2.5,
        err_style=None
    )

    # --- 4. Ideal Scaling Baseline ---
    ax.axhline(100.0, color='gray', linestyle='--', linewidth=2, zorder=1)
    ax.text(1.2, 101.5, "Ideal Parallel Efficiency (100%)", color='gray', fontweight='bold', fontsize=10)

    # --- 5. Smart Annotation Engine (Anti-Collision Compass Clustering) ---
    ymax = df['Efficiency (%)'].max()
    if np.isnan(ymax) or ymax == 0: ymax = 100.0
    
    # Define closeness threshold (8% of dynamic Y-axis range for efficiency)
    collision_threshold = ymax * 0.08 

    for core in df['Cores'].unique():
        sub_df = df[df['Cores'] == core].dropna(subset=['Efficiency (%)'])
        if sub_df.empty: continue
        
        # Sort descending to predictably cluster close points
        sub_df = sub_df.sort_values(by='Efficiency (%)', ascending=False)
        
        clusters = []
        for _, row in sub_df.iterrows():
            val = row['Efficiency (%)']
            
            # If close to the last added point in the current cluster, join the cluster
            if clusters and abs(clusters[-1][-1]['Efficiency (%)'] - val) < collision_threshold:
                clusters[-1].append(row)
            else:
                # Create a new isolated cluster
                clusters.append([row])
        
        # Compass Scattering Matrix: (x_offset, y_offset, ha, va)
        compass = [
            (0, 8, 'center', 'bottom'),   # North
            (0, -12, 'center', 'top'),    # South
            (12, 0, 'left', 'center'),    # East
            (-12, 0, 'right', 'center')   # West
        ]
        
        for cluster in clusters:
            for i, row in enumerate(cluster):
                val = row['Efficiency (%)']
                arch = row['Architecture']
                
                # Cycle through the compass directions for overlapping points
                px, py, pha, pva = compass[i % 4]
                
                ax.annotate(
                    f"{val:.1f}%", 
                    (core, val), 
                    ha=pha, va=pva, 
                    fontsize=9, fontweight='bold', color=palette[arch],
                    xytext=(px, py), textcoords='offset points'
                )

    # --- 6. Axis Formatting ---
    plt.title(f'Parallel Efficiency Decay on {target_res} Workload', fontsize=15, fontweight='bold', pad=20)
    plt.xlabel('Number of Processing Units (Cores / Ranks)', fontsize=12, fontweight='bold', labelpad=15)
    plt.ylabel('Parallel Efficiency (%)', fontsize=12, fontweight='bold', labelpad=15)
    
    # Enforce X-axis ticks to strictly show powers of 2
    x_ticks = [1, 2, 4, 8, 16]
    plt.xticks(x_ticks, fontsize=11, fontweight='bold')
    plt.yticks(fontsize=11)
    
    plt.ylim(0, 120)  # Extended slightly to 120 to accommodate the 101% super-linear scaling text
    plt.xlim(0.5, 17)
    
    plt.legend(
        title='Architecture', 
        title_fontsize=12, 
        fontsize=11, 
        loc='upper right', 
        frameon=True, 
        shadow=True
    )
    
    plt.tight_layout()
    
    out_filename = os.path.join(output_dir, f"strong_scaling_efficiency_{target_res}.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] Curve serialized to: {out_filename}")

if __name__ == "__main__":
    generate_scaling_efficiency_chart(target_res='8K')