"""
Metrics Calculation for Trajectory Analysis

This module provides functions to calculate smoothness and jitter metrics
for hand tracking trajectories.

Metrics:
    - Velocity (1st derivative)
    - Acceleration (2nd derivative)
    - Jerk (3rd derivative) - primary jitter indicator
    - Smoothness Index - normalized velocity variation

Usage:
    >>> from smoothing.metrics import calculate_metrics, calculate_jerk_magnitude
    >>> 
    >>> metrics = calculate_metrics(trajectory)
    >>> print(f"Mean jerk: {metrics['mean_jerk']:.6f}")
    >>> 
    >>> jerk = calculate_jerk_magnitude(trajectory)
"""

import numpy as np


def calculate_metrics(trajectory):
    """
    Calculate comprehensive smoothness metrics for a trajectory.
    
    Computes velocity, acceleration, and jerk statistics to quantify
    trajectory smoothness. Lower jerk indicates smoother motion.
    
    Args:
        trajectory (np.ndarray): Input trajectory of shape (T, D) where
            T is number of time steps and D is dimensionality (typically 3 for XYZ)
    
    Returns:
        dict: Metrics dictionary containing:
            - mean_velocity (float): Average velocity magnitude
            - std_velocity (float): Standard deviation of velocity
            - mean_jerk (float): Average jerk magnitude (key metric)
            - smoothness_index (float): Coefficient of variation of velocity
                (std_velocity / mean_velocity). Lower is smoother.
    
    Example:
        >>> metrics = calculate_metrics(trajectory)
        >>> print(f"Jerk: {metrics['mean_jerk']:.6f} m/frame³")
        >>> print(f"Smoothness: {metrics['smoothness_index']:.4f}")
    
    Note:
        All derivatives are computed in units per frame, not per second.
        To convert to SI units, multiply by (fps)^n where n is the derivative order.
    """
    # Calculate velocity (1st derivative)
    velocity = np.diff(trajectory, axis=0)
    velocity_mag = np.linalg.norm(velocity, axis=1)
    
    # Calculate acceleration (2nd derivative)
    acceleration = np.diff(velocity, axis=0)
    
    # Calculate jerk (3rd derivative) - key metric for jitter
    jerk = np.diff(acceleration, axis=0)
    jerk_mag = np.linalg.norm(jerk, axis=1)
    
    # Calculate metrics
    mean_velocity = np.mean(velocity_mag)
    std_velocity = np.std(velocity_mag)
    mean_jerk = np.mean(jerk_mag)
    
    # Smoothness index (coefficient of variation)
    # Lower values indicate more consistent velocity (smoother motion)
    smoothness_index = std_velocity / (mean_velocity + 1e-10)  # Add epsilon to avoid division by zero
    
    return {
        'mean_velocity': mean_velocity,
        'std_velocity': std_velocity,
        'mean_jerk': mean_jerk,
        'smoothness_index': smoothness_index
    }


def calculate_jerk_magnitude(trajectory):
    """
    Calculate jerk magnitude over time.
    
    Jerk is the third derivative of position (rate of change of acceleration).
    High jerk values indicate jittery, non-smooth motion.
    
    Args:
        trajectory (np.ndarray): Input trajectory of shape (T, D)
    
    Returns:
        np.ndarray: Jerk magnitude time series of shape (T-3,)
            Length is reduced by 3 due to triple differentiation.
    
    Example:
        >>> jerk = calculate_jerk_magnitude(trajectory)
        >>> print(f"Peak jerk: {np.max(jerk):.6f} m/frame³")
    """
    velocity = np.diff(trajectory, axis=0)
    acceleration = np.diff(velocity, axis=0)
    jerk = np.diff(acceleration, axis=0)
    jerk_mag = np.linalg.norm(jerk, axis=1)
    return jerk_mag


def calculate_velocity_magnitude(trajectory):
    """
    Calculate velocity magnitude over time.
    
    Args:
        trajectory (np.ndarray): Input trajectory of shape (T, D)
    
    Returns:
        np.ndarray: Velocity magnitude time series of shape (T-1,)
    """
    velocity = np.diff(trajectory, axis=0)
    velocity_mag = np.linalg.norm(velocity, axis=1)
    return velocity_mag


def calculate_acceleration_magnitude(trajectory):
    """
    Calculate acceleration magnitude over time.
    
    Args:
        trajectory (np.ndarray): Input trajectory of shape (T, D)
    
    Returns:
        np.ndarray: Acceleration magnitude time series of shape (T-2,)
    """
    velocity = np.diff(trajectory, axis=0)
    acceleration = np.diff(velocity, axis=0)
    accel_mag = np.linalg.norm(acceleration, axis=1)
    return accel_mag


def compare_methods(raw_traj, smoothed_trajs, method_names):
    """
    Compare multiple smoothing methods quantitatively.
    
    Args:
        raw_traj (np.ndarray): Original raw trajectory
        smoothed_trajs (list[np.ndarray]): List of smoothed trajectories
        method_names (list[str]): Names of smoothing methods
    
    Returns:
        dict: Comparison results with keys:
            - 'raw': Metrics for raw trajectory
            - method names: Metrics for each smoothed trajectory
            - 'reductions': Jerk reduction percentages
    
    Example:
        >>> results = compare_methods(
        ...     raw_traj,
        ...     [savgol_traj, oneeuro_traj],
        ...     ['Savitzky-Golay', 'One Euro']
        ... )
        >>> print(f"One Euro reduction: {results['reductions']['One Euro']:.1f}%")
    """
    # Calculate metrics for raw trajectory
    raw_metrics = calculate_metrics(raw_traj)
    
    results = {
        'raw': raw_metrics,
        'reductions': {}
    }
    
    # Calculate metrics for each smoothed trajectory
    for traj, name in zip(smoothed_trajs, method_names):
        smoothed_metrics = calculate_metrics(traj)
        results[name] = smoothed_metrics
        
        # Calculate jerk reduction percentage
        jerk_reduction = (1 - smoothed_metrics['mean_jerk'] / raw_metrics['mean_jerk']) * 100
        results['reductions'][name] = jerk_reduction
    
    return results


def calculate_cumulative_stats(results_list, metric_name='mean_jerk'):
    """
    Calculate cumulative statistics across multiple experiments.
    
    Useful for batch processing where you want aggregate statistics
    across multiple clips or frame ranges.
    
    Args:
        results_list (list[dict]): List of results from compare_methods
        metric_name (str): Which metric to aggregate ('mean_jerk', 'smoothness_index', etc.)
    
    Returns:
        dict: Statistics containing:
            - mean: Average across all experiments
            - std: Standard deviation
            - min: Minimum value
            - max: Maximum value
            - count: Number of experiments
    
    Example:
        >>> stats = calculate_cumulative_stats(all_results, 'mean_jerk')
        >>> print(f"Average jerk: {stats['mean']:.6f} ± {stats['std']:.6f}")
    """
    values = [result[metric_name] for result in results_list]
    
    return {
        'mean': np.mean(values),
        'std': np.std(values),
        'min': np.min(values),
        'max': np.max(values),
        'count': len(values)
    }
