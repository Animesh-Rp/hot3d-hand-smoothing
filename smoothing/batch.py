"""
Batch Processing for Multiple Clips and Frame Ranges

This module provides utilities for processing multiple clips and frame ranges,
collecting cumulative statistics across experiments.

Usage:
    >>> from smoothing.batch import BatchProcessor
    >>> from smoothing import SavitzkyGolayFilter, OneEuroFilter
    >>> 
    >>> processor = BatchProcessor(loader)
    >>> processor.add_filter('Savitzky-Golay', SavitzkyGolayFilter())
    >>> processor.add_filter('One Euro', OneEuroFilter())
    >>> results = processor.process_clips(
    ...     clip_indices=range(5),
    ...     frame_ranges=[(0, 100, 1), (100, 200, 1)]
    ... )
    >>> processor.save_results('results/batch_results.json')
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
from smoothing.metrics import calculate_metrics


class BatchProcessor:
    """
    Process multiple clips and frame ranges with smoothing filters.
    
    Attributes:
        loader: AriaClipLoader instance
        filters (dict): Dictionary of filter instances
        results (list): Collected results from processing
    
    Example:
        >>> from smoothing import SavitzkyGolayFilter, OneEuroFilter
        >>> 
        >>> processor = BatchProcessor(loader)
        >>> processor.add_filter('Savitzky-Golay', SavitzkyGolayFilter())
        >>> processor.add_filter('One Euro', OneEuroFilter())
        >>> results = processor.process_clips(range(3), [(0, 100, 1)])
    """
    
    def __init__(self, loader):
        """
        Initialize batch processor.
        
        Args:
            loader: AriaClipLoader instance
        """
        self.loader = loader
        self.filters = {}
        self.results = []
    
    def add_filter(self, name, filter_instance):
        """
        Add a smoothing filter to apply during batch processing.
        
        Args:
            name (str): Name of the filter (e.g., 'Savitzky-Golay')
            filter_instance: Filter instance with apply() method
        """
        self.filters[name] = filter_instance
    
    def process_clips(self, clip_indices, frame_ranges, finger='index', verbose=True):
        """
        Process multiple clips with specified frame ranges.
        
        Args:
            clip_indices (iterable): Indices of clips to process
            frame_ranges (list[tuple]): List of (start, end, step) tuples
            finger (str): Which finger to track ('index', 'thumb', etc.)
            verbose (bool): Print progress information
        
        Returns:
            list[dict]: Results for each clip/range combination
        
        Example:
            >>> results = processor.process_clips(
            ...     clip_indices=range(3),
            ...     frame_ranges=[(0, 100, 1), (100, 200, 1)],
            ...     finger='index'
            ... )
        """
        clips = self.loader.list_available_clips()
        results = []
        
        total_experiments = len(list(clip_indices)) * len(frame_ranges)
        experiment_num = 0
        
        if verbose:
            print("="*80)
            print("BATCH PROCESSING")
            print("="*80)
            print(f"Clips: {len(list(clip_indices))}")
            print(f"Frame ranges: {len(frame_ranges)}")
            print(f"Total experiments: {total_experiments}")
            print("="*80)
            print()
        
        for clip_idx in clip_indices:
            clip_name = clips[clip_idx]
            
            if verbose:
                print(f"Processing clip {clip_idx+1}/{len(list(clip_indices))}: {clip_name}")
            
            try:
                # Load clip
                clip_data = self.loader.load_clip(clip_name, max_frames=None)
                total_frames = clip_data['num_frames']
                
                if verbose:
                    print(f"  Loaded {total_frames} frames")
                
            except Exception as e:
                if verbose:
                    print(f"  Error loading: {e}")
                continue
            
            # Process each frame range
            for range_idx, (start_frame, end_frame, step) in enumerate(frame_ranges):
                experiment_num += 1
                
                # Validate range
                if start_frame >= total_frames:
                    if verbose:
                        print(f"  Range {range_idx+1}: Start frame {start_frame} >= total {total_frames}, skipping")
                    continue
                
                actual_end = min(end_frame, total_frames)
                frame_slice = slice(start_frame, actual_end, step)
                num_frames = len(range(start_frame, actual_end, step))
                
                if num_frames < 10:
                    if verbose:
                        print(f"  Range {range_idx+1}: Only {num_frames} frames, skipping")
                    continue
                
                if verbose:
                    print(f"  Range {range_idx+1}: frames {start_frame}-{actual_end-1} ({num_frames} frames)")
                
                # Extract trajectory
                traj = self.loader.get_fingertip_trajectory(clip_data, finger=finger)[frame_slice]
                
                # Calculate raw metrics
                metrics_raw = calculate_metrics(traj)
                
                # Process with each filter
                filter_results = {}
                for filter_name, filter_instance in self.filters.items():
                    traj_smoothed = filter_instance.apply(traj)
                    metrics_smoothed = calculate_metrics(traj_smoothed)
                    
                    jerk_reduction = (1 - metrics_smoothed['mean_jerk'] / metrics_raw['mean_jerk']) * 100
                    
                    filter_results[filter_name] = {
                        'mean_velocity': float(metrics_smoothed['mean_velocity']),
                        'std_velocity': float(metrics_smoothed['std_velocity']),
                        'mean_jerk': float(metrics_smoothed['mean_jerk']),
                        'smoothness_index': float(metrics_smoothed['smoothness_index']),
                        'jerk_reduction_pct': float(jerk_reduction)
                    }
                    
                    if verbose:
                        print(f"    {filter_name}: {jerk_reduction:.1f}% jerk reduction")
                
                # Store result
                result = {
                    'experiment_num': experiment_num,
                    'clip_name': clip_name,
                    'clip_index': clip_idx,
                    'frame_range': {
                        'start': start_frame,
                        'end': actual_end,
                        'step': step,
                        'num_frames': num_frames
                    },
                    'raw': {
                        'mean_velocity': float(metrics_raw['mean_velocity']),
                        'std_velocity': float(metrics_raw['std_velocity']),
                        'mean_jerk': float(metrics_raw['mean_jerk']),
                        'smoothness_index': float(metrics_raw['smoothness_index'])
                    },
                    'filters': filter_results,
                    'timestamp': datetime.now().isoformat()
                }
                
                results.append(result)
        
        self.results = results
        
        if verbose:
            print()
            print("="*80)
            print(f"Completed {len(results)} experiments")
            print("="*80)
        
        return results
    
    def get_cumulative_stats(self, filter_name):
        """
        Calculate cumulative statistics for a filter across all experiments.
        
        Args:
            filter_name (str): Name of filter to analyze
        
        Returns:
            dict: Statistics containing mean, std, min, max for each metric
        """
        if not self.results:
            return None
        
        # Collect metrics
        jerk_values = []
        smoothness_values = []
        reduction_values = []
        
        for result in self.results:
            if filter_name in result['filters']:
                filter_data = result['filters'][filter_name]
                jerk_values.append(filter_data['mean_jerk'])
                smoothness_values.append(filter_data['smoothness_index'])
                reduction_values.append(filter_data['jerk_reduction_pct'])
        
        return {
            'jerk': {
                'mean': np.mean(jerk_values),
                'std': np.std(jerk_values),
                'min': np.min(jerk_values),
                'max': np.max(jerk_values)
            },
            'smoothness': {
                'mean': np.mean(smoothness_values),
                'std': np.std(smoothness_values),
                'min': np.min(smoothness_values),
                'max': np.max(smoothness_values)
            },
            'reduction': {
                'mean': np.mean(reduction_values),
                'std': np.std(reduction_values),
                'min': np.min(reduction_values),
                'max': np.max(reduction_values)
            },
            'num_experiments': len(jerk_values)
        }
    
    def save_results(self, filepath):
        """
        Save results to JSON file.
        
        Args:
            filepath (str): Path to save results
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Saved results to: {filepath}")
    
    def print_summary(self):
        """Print summary of batch processing results."""
        if not self.results:
            print("No results available")
            return
        
        print("\n" + "="*80)
        print("BATCH PROCESSING SUMMARY")
        print("="*80)
        
        for filter_name in self.filters.keys():
            stats = self.get_cumulative_stats(filter_name)
            if stats:
                print(f"\n{filter_name}:")
                print(f"  Jerk Reduction: {stats['reduction']['mean']:.1f}% ± {stats['reduction']['std']:.1f}%")
                print(f"  Mean Jerk: {stats['jerk']['mean']:.6f} ± {stats['jerk']['std']:.6f}")
                print(f"  Smoothness: {stats['smoothness']['mean']:.4f} ± {stats['smoothness']['std']:.4f}")
                print(f"  Experiments: {stats['num_experiments']}")
        
        print("="*80)
