"""
Temporal Smoothing Package for Hand Tracking

This package provides filters, metrics, and visualization tools for
smoothing hand tracking trajectories and reducing jitter.

Modules:
    - filters: Smoothing filter implementations
    - metrics: Trajectory quality metrics
    - visualization: Plotting functions
    - batch: Batch processing utilities

Quick Start:
    >>> from smoothing import SavitzkyGolayFilter, OneEuroFilter
    >>> from smoothing.metrics import calculate_metrics
    >>> 
    >>> # Apply filter
    >>> filter = OneEuroFilter(freq=30.0, mincutoff=1.0, beta=0.007)
    >>> smoothed = filter.apply(raw_trajectory)
    >>> 
    >>> # Calculate metrics
    >>> metrics = calculate_metrics(smoothed)
    >>> print(f"Jerk: {metrics['mean_jerk']:.6f}")
"""

from .filters import SavitzkyGolayFilter, OneEuroFilter
from .metrics import calculate_metrics, calculate_jerk_magnitude
from .batch import BatchProcessor

__all__ = [
    'SavitzkyGolayFilter',
    'OneEuroFilter',
    'calculate_metrics',
    'calculate_jerk_magnitude',
    'BatchProcessor',
]

__version__ = '1.0.0'
