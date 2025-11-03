"""
Visualization Functions for Trajectory Analysis

This module provides plotting functions for visualizing raw and smoothed
trajectories, derivatives, and comparison metrics.

Functions:
    - plot_trajectory_comparison: Compare raw vs smoothed trajectories
    - plot_jerk_comparison: Visualize jerk reduction
    - plot_derivatives: Show velocity, acceleration, jerk
    - plot_metrics_table: Display metrics in table format

Usage:
    >>> from smoothing.visualization import plot_trajectory_comparison
    >>> 
    >>> fig = plot_trajectory_comparison(
    ...     raw_traj, savgol_traj, oneeuro_traj,
    ...     labels=['Raw', 'Savitzky-Golay', 'One Euro']
    ... )
    >>> fig.savefig('comparison.png')
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Color scheme for consistent plotting
COLORS = {
    'raw': '#FF0000',       # Bright Red
    'savgol': '#0066FF',    # Bright Blue
    'oneeuro': '#00CC00',   # Bright Green
}

LINE_STYLES = {
    'raw': '-',             # Solid
    'savgol': '--',         # Dashed
    'oneeuro': ':',         # Dotted
}


def plot_trajectory_comparison(raw_traj, smoothed_trajs, labels, fps=30, 
                               figsize=(14, 10), save_path=None):
    """
    Plot comparison of raw and smoothed trajectories.
    
    Creates a 3-panel figure showing X, Y, Z coordinates over time for
    raw and smoothed trajectories.
    
    Args:
        raw_traj (np.ndarray): Raw trajectory (T, 3)
        smoothed_trajs (list[np.ndarray]): List of smoothed trajectories
        labels (list[str]): Labels for each trajectory (including raw)
        fps (int): Frame rate for time axis
        figsize (tuple): Figure size
        save_path (str, optional): Path to save figure
    
    Returns:
        matplotlib.figure.Figure: The created figure
    
    Example:
        >>> fig = plot_trajectory_comparison(
        ...     raw_traj, 
        ...     [savgol_traj, oneeuro_traj],
        ...     ['Raw', 'Savitzky-Golay', 'One Euro']
        ... )
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize)
    fig.suptitle('Trajectory Comparison: Raw vs Smoothed', fontweight='bold', fontsize=14)
    
    time = np.arange(len(raw_traj)) / fps
    coords = ['X', 'Y', 'Z']
    
    for i, (ax, coord) in enumerate(zip(axes, coords)):
        # Plot raw trajectory
        ax.plot(time, raw_traj[:, i], 
                color=COLORS['raw'], linewidth=3, alpha=0.9,
                label=labels[0], linestyle=LINE_STYLES['raw'], zorder=1)
        
        # Plot smoothed trajectories
        line_styles = ['--', ':', '-.']
        for j, (traj, label) in enumerate(zip(smoothed_trajs, labels[1:])):
            style_idx = min(j, len(line_styles) - 1)
            ax.plot(time, traj[:, i],
                   linewidth=2.5, alpha=0.85,
                   label=label, linestyle=line_styles[style_idx], zorder=j+2)
        
        ax.set_ylabel(f'{coord} (m)', fontsize=11, fontweight='bold')
        ax.set_title(f'{coord}-axis Coordinate', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
    
    axes[-1].set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_jerk_comparison(raw_traj, smoothed_trajs, labels,
                        figsize=(14, 8), save_path=None):
    """
    Plot jerk magnitude comparison to visualize jitter reduction.
    
    Creates a 2-panel figure:
    1. Jerk over time for all methods
    2. Histogram distribution of jerk values
    
    Args:
        raw_traj (np.ndarray): Raw trajectory
        smoothed_trajs (list[np.ndarray]): List of smoothed trajectories
        labels (list[str]): Labels for each trajectory
        figsize (tuple): Figure size
        save_path (str, optional): Path to save figure
    
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    from smoothing.metrics import calculate_jerk_magnitude
    
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    fig.suptitle('Jitter Reduction: Jerk Magnitude Comparison', 
                 fontweight='bold', fontsize=14)
    
    # Calculate jerk for all trajectories
    jerk_raw = calculate_jerk_magnitude(raw_traj)
    jerks_smoothed = [calculate_jerk_magnitude(traj) for traj in smoothed_trajs]
    
    # Plot 1: Jerk over time
    ax = axes[0]
    frames = np.arange(len(jerk_raw))
    
    ax.plot(frames, jerk_raw, 
           color=COLORS['raw'], linewidth=3, alpha=0.9,
           label=labels[0], linestyle=LINE_STYLES['raw'], zorder=1)
    
    line_styles = ['--', ':', '-.']
    for i, (jerk, label) in enumerate(zip(jerks_smoothed, labels[1:])):
        style_idx = min(i, len(line_styles) - 1)
        ax.plot(frames, jerk,
               linewidth=2.5, alpha=0.85,
               label=label, linestyle=line_styles[style_idx], zorder=i+2)
    
    ax.set_ylabel('Jerk Magnitude (m/frame³)', fontsize=11, fontweight='bold')
    ax.set_title('Jerk Over Time', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    
    # Plot 2: Jerk distribution
    ax = axes[1]
    bins = 30
    
    ax.hist(jerk_raw, bins=bins, color=COLORS['raw'], alpha=0.6,
           label=f'{labels[0]} (μ={np.mean(jerk_raw):.4f})',
           edgecolor='black', linewidth=0.8)
    
    colors_alt = ['#0066FF', '#00CC00', '#FF9900']
    for i, (jerk, label) in enumerate(zip(jerks_smoothed, labels[1:])):
        color = colors_alt[i % len(colors_alt)]
        ax.hist(jerk, bins=bins, color=color, alpha=0.6,
               label=f'{label} (μ={np.mean(jerk):.4f})',
               edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Jerk Magnitude (m/frame³)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax.set_title('Jerk Distribution', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_derivatives(trajectory, title='Motion Derivatives',
                    figsize=(12, 8), save_path=None):
    """
    Plot velocity, acceleration, and jerk for a single trajectory.
    
    Args:
        trajectory (np.ndarray): Input trajectory (T, 3)
        title (str): Figure title
        figsize (tuple): Figure size
        save_path (str, optional): Path to save figure
    
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize)
    fig.suptitle(title, fontweight='bold', fontsize=14)
    
    # Calculate derivatives
    velocity_mag = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
    accel_mag = np.linalg.norm(np.diff(np.diff(trajectory, axis=0), axis=0), axis=1)
    jerk_mag = np.linalg.norm(np.diff(np.diff(np.diff(trajectory, axis=0), axis=0), axis=0), axis=1)
    
    # Velocity
    axes[0].plot(velocity_mag, 'b-', linewidth=1, alpha=0.7)
    axes[0].set_ylabel('Velocity\n(m/frame)', fontsize=10, fontweight='bold')
    axes[0].set_title('1st Derivative: Velocity', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Acceleration
    axes[1].plot(accel_mag, color='orange', linewidth=1, alpha=0.7)
    axes[1].set_ylabel('Acceleration\n(m/frame²)', fontsize=10, fontweight='bold')
    axes[1].set_title('2nd Derivative: Acceleration', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    # Jerk
    axes[2].plot(jerk_mag, 'r-', linewidth=1, alpha=0.7)
    axes[2].set_ylabel('Jerk\n(m/frame³)', fontsize=10, fontweight='bold')
    axes[2].set_title('3rd Derivative: Jerk (KEY METRIC)', fontsize=11)
    axes[2].set_xlabel('Frame', fontsize=10, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_metrics_table(metrics_dict, figsize=(10, 4), save_path=None):
    """
    Display metrics comparison in a formatted table.
    
    Args:
        metrics_dict (dict): Dictionary from compare_methods()
        figsize (tuple): Figure size
        save_path (str, optional): Path to save figure
    
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    import pandas as pd
    
    # Prepare data for table
    rows = []
    for method, metrics in metrics_dict.items():
        if method == 'reductions':
            continue
        row = {
            'Method': method.title(),
            'Mean Jerk': f"{metrics['mean_jerk']:.6f}",
            'Smoothness Index': f"{metrics['smoothness_index']:.4f}",
            'Mean Velocity': f"{metrics['mean_velocity']:.6f}",
        }
        if method != 'raw' and 'reductions' in metrics_dict:
            reduction = metrics_dict['reductions'].get(method, 0)
            row['Jerk Reduction (%)'] = f"{reduction:.1f}%"
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df.values, colLabels=df.columns,
                    cellLoc='center', loc='center',
                    colWidths=[0.2] * len(df.columns))
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style rows
    for i in range(1, len(df) + 1):
        for j in range(len(df.columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.title('Smoothing Methods Comparison', fontsize=14, fontweight='bold', pad=20)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
