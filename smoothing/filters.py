"""
Temporal Smoothing Filters for Hand Tracking

This module provides implementations of temporal smoothing filters designed
to reduce jitter in hand tracking trajectories.

Filters:
    - SavitzkyGolayFilter: Polynomial fitting for offline smoothing
    - OneEuroFilter: Adaptive low-pass filter for real-time smoothing

Usage:
    >>> from smoothing.filters import SavitzkyGolayFilter, OneEuroFilter
    >>> 
    >>> # Savitzky-Golay (offline)
    >>> sg_filter = SavitzkyGolayFilter(window_length=5, polyorder=2)
    >>> smoothed = sg_filter.apply(trajectory)
    >>> 
    >>> # One Euro (online/causal)
    >>> oe_filter = OneEuroFilter(freq=30.0, mincutoff=1.0, beta=0.007)
    >>> smoothed = oe_filter.apply(trajectory)
"""

import numpy as np
from scipy.signal import savgol_filter


class SavitzkyGolayFilter:
    """
    Savitzky-Golay filter for trajectory smoothing.
    
    Fits a polynomial to a local window of data points, effectively smoothing
    while preserving important features like peaks. Good for offline/batch
    processing where entire trajectory is available.
    
    Attributes:
        window_length (int): Size of the smoothing window (must be odd)
        polyorder (int): Order of polynomial to fit
        mode (str): How to handle boundaries ('interp', 'nearest', etc.)
    
    Example:
        >>> filter = SavitzkyGolayFilter(window_length=5, polyorder=2)
        >>> smoothed_traj = filter.apply(raw_trajectory)
    """
    
    def __init__(self, window_length=5, polyorder=2, mode='interp'):
        """
        Initialize Savitzky-Golay filter.
        
        Args:
            window_length (int): Size of window (must be odd, >= polyorder+2)
            polyorder (int): Order of polynomial (typically 2 or 3)
            mode (str): Boundary handling mode. Options:
                - 'interp': Interpolate at boundaries (recommended)
                - 'nearest': Use nearest value
                - 'mirror': Mirror signal at boundaries
        
        Raises:
            ValueError: If window_length is even or < polyorder+2
        """
        if window_length % 2 == 0:
            raise ValueError("window_length must be odd")
        if window_length < polyorder + 2:
            raise ValueError(f"window_length ({window_length}) must be >= polyorder+2 ({polyorder+2})")
        
        self.window_length = window_length
        self.polyorder = polyorder
        self.mode = mode
    
    def apply(self, trajectory):
        """
        Apply Savitzky-Golay smoothing to trajectory.
        
        Args:
            trajectory (np.ndarray): Input trajectory of shape (T, D) where
                T is number of time steps and D is dimensionality (typically 3 for XYZ)
        
        Returns:
            np.ndarray: Smoothed trajectory with same shape as input
        """
        if trajectory.ndim == 1:
            # Single dimension
            return savgol_filter(trajectory, self.window_length, self.polyorder, mode=self.mode)
        else:
            # Multi-dimensional - apply to each dimension
            smoothed = np.zeros_like(trajectory)
            for dim in range(trajectory.shape[1]):
                smoothed[:, dim] = savgol_filter(
                    trajectory[:, dim],
                    window_length=self.window_length,
                    polyorder=self.polyorder,
                    mode=self.mode
                )
            return smoothed
    
    def __repr__(self):
        return f"SavitzkyGolayFilter(window={self.window_length}, poly={self.polyorder})"


class OneEuroFilter:
    """
    One Euro Filter for adaptive trajectory smoothing.
    
    An adaptive low-pass filter that adjusts its cutoff frequency based on
    signal velocity. Designed for real-time/low-latency applications. The filter
    is more aggressive (smoother) when motion is slow and less aggressive when
    motion is fast, preserving responsiveness.
    
    Reference:
        Casiez, G., Roussel, N., & Vogel, D. (2012). "1€ Filter: A Simple
        Speed-based Low-pass Filter for Noisy Input in Interactive Systems."
        CHI 2012.
    
    Attributes:
        freq (float): Sampling frequency in Hz
        mincutoff (float): Minimum cutoff frequency (Hz) - controls baseline smoothing
        beta (float): Speed coefficient - controls adaptivity to velocity
        dcutoff (float): Cutoff for derivative filtering (Hz)
    
    Example:
        >>> filter = OneEuroFilter(freq=30.0, mincutoff=1.0, beta=0.007)
        >>> smoothed_traj = filter.apply(raw_trajectory)
    """
    
    def __init__(self, freq=30.0, mincutoff=1.0, beta=0.007, dcutoff=1.0):
        """
        Initialize One Euro Filter.
        
        Args:
            freq (float): Sampling frequency in Hz (e.g., 30 for 30 FPS)
            mincutoff (float): Minimum cutoff frequency in Hz (default: 1.0)
                - Lower values = more smoothing
                - Typical range: 0.5 - 2.0 Hz
            beta (float): Speed coefficient (default: 0.007)
                - Higher values = more responsive to fast motion
                - Typical range: 0.001 - 0.01
            dcutoff (float): Cutoff for derivative filtering (default: 1.0)
                - Usually set to 1.0 Hz
        """
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
    
    def apply(self, trajectory):
        """
        Apply One Euro Filter to trajectory.
        
        This creates a new filter instance for each dimension to maintain
        proper state isolation.
        
        Args:
            trajectory (np.ndarray): Input trajectory of shape (T, D) where
                T is number of time steps and D is dimensionality
        
        Returns:
            np.ndarray: Smoothed trajectory with same shape as input
        """
        if trajectory.ndim == 1:
            # Single dimension
            filter_1d = OneEuroFilter1D(self.freq, self.mincutoff, self.beta, self.dcutoff)
            smoothed = np.zeros_like(trajectory)
            for i in range(len(trajectory)):
                smoothed[i] = filter_1d.filter(trajectory[i])
            return smoothed
        else:
            # Multi-dimensional - apply to each dimension independently
            smoothed = np.zeros_like(trajectory)
            for dim in range(trajectory.shape[1]):
                filter_1d = OneEuroFilter1D(self.freq, self.mincutoff, self.beta, self.dcutoff)
                for i in range(len(trajectory)):
                    smoothed[i, dim] = filter_1d.filter(trajectory[i, dim])
            return smoothed
    
    def __repr__(self):
        return f"OneEuroFilter(freq={self.freq}Hz, mincutoff={self.mincutoff}, beta={self.beta})"


class OneEuroFilter1D:
    """
    1D One Euro Filter implementation (internal use).
    
    This class maintains state for filtering a single dimension. Do not use
    directly - use OneEuroFilter instead, which handles multi-dimensional data.
    """
    
    def __init__(self, freq=30.0, mincutoff=1.0, beta=0.007, dcutoff=1.0):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = 0.0
    
    def filter(self, x, te=None):
        """
        Filter a single sample.
        
        Args:
            x (float): Current input value
            te (float, optional): Time elapsed since last sample.
                If None, uses 1/freq
        
        Returns:
            float: Filtered value
        """
        if te is None:
            te = 1.0 / self.freq
        
        # Initialize on first call
        if self.x_prev is None:
            self.x_prev = x
            return x
        
        # Calculate derivative (velocity)
        dx = (x - self.x_prev) / te
        
        # Smooth derivative with low-pass filter
        alpha_d = self._smoothing_factor(te, self.dcutoff)
        dx_smooth = alpha_d * dx + (1 - alpha_d) * self.dx_prev
        
        # Adaptive cutoff frequency based on velocity
        cutoff = self.mincutoff + self.beta * abs(dx_smooth)
        
        # Smooth signal with adaptive low-pass filter
        alpha = self._smoothing_factor(te, cutoff)
        x_smooth = alpha * x + (1 - alpha) * self.x_prev
        
        # Update state for next iteration
        self.x_prev = x_smooth
        self.dx_prev = dx_smooth
        
        return x_smooth
    
    def _smoothing_factor(self, te, cutoff):
        """
        Calculate smoothing factor (alpha) from cutoff frequency.
        
        Args:
            te (float): Time elapsed
            cutoff (float): Cutoff frequency in Hz
        
        Returns:
            float: Smoothing factor in [0, 1]
        """
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / te)
