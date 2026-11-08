"""
src/xai/topomap_generator.py
Publication-quality 2D Scalp Topography and Functional Connectivity Visualizer.
Uses SciPy 2D spatial interpolation on a realistic 10-20 head montage.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.interpolate import griddata
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from benchmark.config import EEG_CH
from src.xai.cortical_mapping import ELECTRODE_MONTAGE, TASK_CORTICAL_MAPPINGS


def _get_channel_xy() -> Tuple[np.ndarray, np.ndarray]:
    """Returns (xs, ys) coordinates for the 14 EEG channels."""
    xs = np.array([ELECTRODE_MONTAGE[ch]["coord_2d"][0] for ch in EEG_CH])
    ys = np.array([ELECTRODE_MONTAGE[ch]["coord_2d"][1] for ch in EEG_CH])
    return xs, ys


def plot_topomap(
    values: np.ndarray,
    title: str = "Cortical Activation",
    ax: Optional[plt.Axes] = None,
    cmap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    show_labels: bool = True,
    res: int = 150,
) -> plt.Axes:
    """
    Plots a 2D EEG scalp topomap with interpolated contours and head outline.

    Args:
        values: (14,) array of electrode intensities
        title: Title of the subplot
        ax: Matplotlib axes (optional)
        cmap: Colormap name
        vmin, vmax: Color scale bounds
        show_labels: If True, prints electrode names
        res: Grid resolution
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0B0F19")
        ax.set_facecolor("#0B0F19")

    xs, ys = _get_channel_xy()

    # Create 2D interpolation grid inside unit disc
    grid_x, grid_y = np.mgrid[-1.1:1.1:complex(0, res), -1.1:1.1:complex(0, res)]
    dist_from_center = np.sqrt(grid_x**2 + grid_y**2)

    # 2D Interpolation (linear with nearest fallback for boundary smoothness)
    grid_z = griddata((xs, ys), values, (grid_x, grid_y), method="cubic")
    grid_z_near = griddata((xs, ys), values, (grid_x, grid_y), method="nearest")
    grid_z = np.where(np.isnan(grid_z), grid_z_near, grid_z)

    # Mask outside the head radius (r = 1.0)
    grid_z = np.ma.masked_where(dist_from_center > 0.98, grid_z)

    # 1. Plot smooth contour fill
    levels = np.linspace(vmin, vmax, 35)
    cf = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap=cmap, extend="both")

    # 2. Draw head silhouette (Circumference)
    head_circle = plt.Circle((0, 0), 1.0, color="#64748B", fill=False, linewidth=2.5, zorder=3)
    ax.add_patch(head_circle)

    # 3. Draw nose marker (triangle pointing up at Y=1.0)
    nose_x = [-0.14, 0.0, 0.14]
    nose_y = [0.98, 1.15, 0.98]
    ax.plot(nose_x, nose_y, color="#64748B", linewidth=2.5, zorder=3)

    # 4. Draw ears (ellipses at X = +/- 1.0)
    left_ear = patches.Arc((-1.01, 0), 0.12, 0.35, angle=0, theta1=90, theta2=270, color="#64748B", linewidth=2.5, zorder=3)
    right_ear = patches.Arc((1.01, 0), 0.12, 0.35, angle=0, theta1=270, theta2=90, color="#64748B", linewidth=2.5, zorder=3)
    ax.add_patch(left_ear)
    ax.add_patch(right_ear)

    # 5. Draw electrode dots and text labels
    for ch, x, y, v in zip(EEG_CH, xs, ys, values):
        ax.scatter(x, y, s=55, color="#FFFFFF", edgecolor="#0B0F19", linewidth=1.5, zorder=5)
        if show_labels:
            ax.text(x, y + 0.07, ch, ha="center", va="center", color="#F8FAFC", fontsize=8, fontweight="bold", zorder=6)

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color="#F8FAFC", fontsize=11, fontweight="bold", pad=12)

    return ax


def plot_connectivity_topomap(
    adj_matrix: np.ndarray,
    electrode_weights: np.ndarray,
    title: str = "GATv2 Functional Connectivity Network",
    top_k_edges: int = 12,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Renders the 14-electrode montage with GATv2 attention edges connecting synchronized regions.
    """
    fig, ax = plt.subplots(figsize=(6, 6), facecolor="#0B0F19") if ax is None else (ax.figure, ax)
    ax.set_facecolor("#0B0F19")

    xs, ys = _get_channel_xy()

    # Draw head circle, nose, and ears
    head_circle = plt.Circle((0, 0), 1.0, edgecolor="#334155", fill=True, facecolor="#1E293B", linewidth=2.0, zorder=1)
    ax.add_patch(head_circle)
    ax.plot([-0.14, 0.0, 0.14], [0.98, 1.15, 0.98], color="#64748B", linewidth=2.0, zorder=2)
    ax.add_patch(patches.Arc((-1.01, 0), 0.12, 0.35, angle=0, theta1=90, theta2=270, color="#64748B", linewidth=2.0, zorder=2))
    ax.add_patch(patches.Arc((1.01, 0), 0.12, 0.35, angle=0, theta1=270, theta2=90, color="#64748B", linewidth=2.0, zorder=2))

    # Identify top-k strongest edges
    edges = []
    for i in range(len(EEG_CH)):
        for j in range(i + 1, len(EEG_CH)):
            w = (adj_matrix[i, j] + adj_matrix[j, i]) / 2.0
            edges.append((w, i, j))
    edges.sort(reverse=True, key=lambda x: x[0])
    selected_edges = edges[:top_k_edges]

    max_w = selected_edges[0][0] if selected_edges else 1.0

    # Draw attention connection lines
    for w, i, j in selected_edges:
        norm_w = float(w / (max_w + 1e-8))
        color = plt.colormaps["cool"](norm_w)
        ax.plot(
            [xs[i], xs[j]],
            [ys[i], ys[j]],
            color=color,
            linewidth=1.2 + 2.8 * norm_w,
            alpha=0.35 + 0.55 * norm_w,
            zorder=3,
        )

    # Draw electrode nodes sized by activation
    for i, (ch, x, y) in enumerate(zip(EEG_CH, xs, ys)):
        node_size = 120 + 280 * float(electrode_weights[i])
        ax.scatter(x, y, s=node_size, color="#06B6D4", edgecolor="#FFFFFF", linewidth=2.0, zorder=5)
        ax.text(x, y - 0.11, ch, ha="center", va="center", color="#F8FAFC", fontsize=8.5, fontweight="bold", zorder=6)

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold", pad=15)

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="#0B0F19")

    return fig


def plot_multitask_topomaps(
    task_saliencies: Dict[str, np.ndarray],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Renders a 1x5 panel comparing cortical topomaps across all 5 cognitive tasks.
    """
    task_names = ["Mental Arithmetic", "Pattern Recognition", "Working Memory", "Reading Comprehension", "Sustained Attention"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), facecolor="#0B0F19")

    cmaps = ["YlOrRd", "Purples", "Blues", "Greens", "cool"]

    for idx, (tname, cmap) in enumerate(zip(task_names, cmaps)):
        vals = task_saliencies.get(tname, np.ones(14) * 0.5)
        plot_topomap(vals, title=tname, ax=axes[idx], cmap=cmap, vmin=0.0, vmax=1.0)

    fig.suptitle("Cortical Region Saliency & Activation Topography Across Cognitive Tasks", color="#F8FAFC", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="#0B0F19")

    return fig
