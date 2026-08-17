"""
@file plot_efficiency.py
@brief Generates a publication-grade Strong Scaling Efficiency Line Chart.

Technical Details:
- Filters telemetry for a strictly fixed workload (e.g., 8K Resolution).
- X-axis: Number of processing units (Cores/Threads/Ranks) in powers of 2.
- Y-axis: Parallel Efficiency (%).
- Visualizes the exponential decay of efficiency due to Amdahl's Law and Communication overhead.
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
    # Convert Filename to standardized resolution string
    def extract_resolution(filename):
        name = str(filename).lower()
        if '720p' in name: return '720p'
        if '1080p' in name: return '1080p'
        if '1440p' in name: return '1440p'
        if '4k' in name: return '4K'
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
        errorbar=None
    )

    # --- 4. Ideal Scaling Baseline ---
    ax.axhline(100.0, color='gray', linestyle='--', linewidth=2, zorder=1)
    ax.text(1.2, 101.5, "Ideal Parallel Efficiency (100%)", color='gray', fontweight='bold', fontsize=10)

    # --- 5. Axis Formatting ---
    plt.title(f'Parallel Efficiency Decay on {target_res} Workload', fontsize=15, fontweight='bold', pad=20)
    plt.xlabel('Number of Processing Units (Cores / Ranks)', fontsize=12, fontweight='bold', labelpad=15)
    plt.ylabel('Parallel Efficiency (%)', fontsize=12, fontweight='bold', labelpad=15)
    
    # Enforce X-axis ticks to strictly show powers of 2
    x_ticks = [1, 2, 4, 8, 16]
    plt.xticks(x_ticks, fontsize=11, fontweight='bold')
    plt.yticks(fontsize=11)
    
    plt.ylim(0, 115)
    plt.xlim(0.5, 17)
    
    #plt.legend(title='Architecture', title_fontsize=11, fontsize=11, loc='lower left', frameon=True, shadow=True)
    plt.legend(
            title='Architecture', 
            title_fontsize=12, 
            fontsize=11, 
            loc='upper left', 
            bbox_to_anchor=(1.02, 1), 
            frameon=True, 
            shadow=True
        )
    
    # --- 6. Data Annotation (Add values to the points) ---
    for arch in df['Architecture'].unique():
        arch_data = df[df['Architecture'] == arch]
        for _, row in arch_data.iterrows():
            plt.text(
                row['Cores'], row['Efficiency (%)'] + 3, 
                f"{row['Efficiency (%)']:.1f}%", 
                ha='center', va='bottom', 
                fontsize=9, fontweight='bold', 
                color=palette[arch]
            )

    plt.tight_layout()
    
    out_filename = os.path.join(output_dir, f"strong_scaling_efficiency_{target_res}.png")
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] Curve serialized to: {out_filename}")

if __name__ == "__main__":
    # You can change target_res to '4K' or '1080p' to compare how smaller datasets decay even faster
    generate_scaling_efficiency_chart(target_res='8K')