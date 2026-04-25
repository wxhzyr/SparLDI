import matplotlib.pyplot as plt
import os

def plot_matrices(original_matrix, completed_matrix, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    im1 = ax1.imshow(original_matrix, cmap='viridis', aspect='auto')
    ax1.set_title("Original Matrix")
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(completed_matrix, cmap='viridis', aspect='auto')
    ax2.set_title("Completed Matrix")
    fig.colorbar(im2, ax=ax2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=450)
    plt.close()

from typing import Dict, Tuple
import numpy as np

def save_refinement_snapshot(A: np.ndarray, B: np.ndarray, nameA: str, nameB: str, output_dir: str, bounds: Dict[str, Tuple[float, float]]) -> None:
    """为优化的特定epoch保存一张对比快照。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    lon_bounds, lat_bounds = bounds['lon_bounds'], bounds['lat_bounds']
    
    axes[0].scatter(A[:, 0], A[:, 1], s=1, alpha=0.5, c='blue')
    axes[0].set_title(nameA)
    axes[0].set_xlim(lon_bounds)
    axes[0].set_ylim(lat_bounds)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    axes[1].scatter(B[:, 0], B[:, 1], s=1, alpha=0.5, c='green')
    axes[1].set_title(nameB)
    axes[1].set_xlabel('Longitude')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.suptitle(f'Comparison between {nameA} and {nameB}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.savefig(output_dir, dpi=300)
    plt.close(fig)