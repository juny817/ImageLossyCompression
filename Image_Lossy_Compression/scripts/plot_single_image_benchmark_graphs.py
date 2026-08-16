import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def generate_compute_time_barchart_with_labels(csv_path="hpc_single_image_results.csv"):
    """
    Parses HPC benchmark telemetry data from a CSV file and generates a publication-grade
    grouped bar chart comparing compute times across heterogeneous architectures (OpenMP, CUDA, MPI)
    and varying workload resolutions (720p up to 8K).
    
    Design Specifications:
        - Y-axis employs a logarithmic scale (log10) to accommodate orders-of-magnitude 
          execution time differentials.
        - Automatically computes and overlays floating-point compute time annotations 
          using log-space multiplicative positioning offsets.
        - Sorts input resolutions deterministically based on total pixel counts.

    Args:
        csv_path (str): Path to the source CSV benchmark results file.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[FATAL] Benchmark dataset not found at '{csv_path}'. Verify file path integrity.")
        return

    # --- 1. Taxonomy & Architecture Label Mapping ---
    def get_config_label(row):
        """Maps raw architecture telemetry into cleanly formatted category labels for the X-axis."""
        arch = row['Architecture']
        cores = str(row['Cores/Threads'])
        if arch == 'OpenMP' and cores == '1':
            return 'Baseline\n(OMP 1-Thread)'
        elif arch == 'OpenMP':
            return f'OpenMP\n({cores}-Threads)'
        elif arch == 'CUDA':
            return 'CUDA\n(GPU SIMT)'
        elif arch == 'MPI':
            return f'MPI\n({cores}-Ranks)'
        return arch

    df['Config'] = df.apply(get_config_label, axis=1)

    # --- 2. Deterministic Resolution Sorting ---
    def extract_resolution_pixels(res_string):
        """Computes total pixel count from resolution strings ('WxH') for strict spatial ordering."""
        if pd.isna(res_string) or res_string == "Unknown":
            return 0
        try:
            w, h = map(int, res_string.lower().split('x'))
            return w * h
        except ValueError:
            return 0

    df['Total_Pixels'] = df['Resolution'].apply(extract_resolution_pixels)
    resolution_order = sorted(df['Resolution'].unique(), key=lambda x: extract_resolution_pixels(x))

    config_order = [
        'Baseline\n(OMP 1-Thread)', 
        'OpenMP\n(16-Threads)', 
        'CUDA\n(GPU SIMT)', 
        'MPI\n(8-Ranks)'
    ]

    # --- 3. Canvas Initialization & Plotting ---
    plt.figure(figsize=(15, 8))
    sns.set_theme(style="whitegrid")

    palette = sns.color_palette("viridis", n_colors=len(resolution_order))

    ax = sns.barplot(
        data=df,
        x='Config',
        y='Compression Time (s)',
        hue='Resolution',
        order=config_order,
        hue_order=resolution_order,
        palette=palette,
        edgecolor='black',
        linewidth=0.8
    )

    # --- 4. Axis Styling & Logarithmic Transformation ---
    # Enforce logarithmic scaling on the Y-axis to handle multi-order execution time gaps
    plt.yscale('log')
    plt.title('HPC Architecture Performance Comparison Across Resolutions', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Architecture Configuration', fontsize=12, fontweight='bold', labelpad=15)
    plt.ylabel('Compute Time in Seconds (Log Scale)', fontsize=12, fontweight='bold', labelpad=15)

    plt.grid(True, which="both", ls="--", alpha=0.6)
    plt.xticks(fontsize=11, fontweight='bold')
    plt.yticks(fontsize=11)

    # --- 5. Dynamic Data Annotation (Log-Space Multiplicative Offset) ---
    for p in ax.patches:
        height = p.get_height()
        # Filter out NaN or zero-height patches caused by missing categorical mappings
        if np.isnan(height) or height <= 0:
            continue
            
        # Adaptive precision formatting: higher precision for sub-millisecond durations
        if height < 0.01:
            text_str = f"{height:.4f}"
        elif height < 1.0:
            text_str = f"{height:.3f}"
        else:
            text_str = f"{height:.2f}"

        # Compute horizontal centroid of the target bar patch
        x_center = p.get_x() + p.get_width() / 2.0
        
        # CRITICAL: In logarithmic coordinate spaces, positional offsets must be multiplicative,
        # not additive, to maintain proportional clearance above the bar top.
        y_pos = height * 1.15 

        ax.annotate(
            text_str,
            (x_center, y_pos),
            ha='center',
            va='bottom',
            fontsize=8,
            fontweight='bold',
            color='black',
            rotation=30  # Rotate labels by 30 degrees to prevent horizontal text collisions
        )

    # --- 6. Viewport Padding & Legend Optimization ---
    # Expand upper Y-axis margin to prevent topmost text annotations from clipping
    ymin, ymax = plt.ylim()
    plt.ylim(ymin, ymax * 2.5)

    # Position legend externally to the right to preserve canvas aspect ratio and legibility
    plt.legend(
        title='Image Resolution', 
        fontsize=11, 
        title_fontsize=12, 
        loc='upper left', 
        bbox_to_anchor=(1.02, 1)
    )

    plt.tight_layout()

    # --- 7. Vector Serialization ---
    output_filename = "compute_time_grouped_barchart_labeled.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n[SUCCESS] Labeled grouped bar chart successfully generated and serialized to: {output_filename}")

if __name__ == "__main__":
    generate_compute_time_barchart_with_labels()