"""
Coordinate System Validation Tests

Validates that the millimeter-to-meter coordinate conversion is correctly
applied in the UmeTrack forward kinematics pipeline. Ensures hand keypoint
positions are in reasonable ranges for actual hand movements.

Expected Ranges:
    - Position variation: 0.001m - 1.0m (1mm - 100cm)
    - Movement speed: < 2.0 m/s (< 200 cm/s)
    - Path lengths should be reasonable for hand gestures

Usage:
    python tests/test_coordinate_system.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.data_loader import AriaClipLoader


def test_coordinate_ranges():
    """Test that coordinate ranges are reasonable after mm→m conversion."""
    
    print("=" * 80)
    print("COORDINATE SYSTEM VALIDATION")
    print("=" * 80)
    
    # Initialize loader
    loader = AriaClipLoader()
    
    # Load a sample clip
    clip_name = "clip-001849"
    print(f"\nLoading: {clip_name}")
    clip_data = loader.load_clip(clip_name, max_frames=100)
    
    # Get index finger trajectory
    traj = loader.get_fingertip_trajectory(clip_data, finger='index')
    
    print(f"Trajectory shape: {traj.shape}")
    print(f"Duration: {len(traj)/30:.1f}s @ 30 FPS")
    
    # Calculate ranges
    x_range = np.ptp(traj[:, 0])  # peak-to-peak (max - min)
    y_range = np.ptp(traj[:, 1])
    z_range = np.ptp(traj[:, 2])
    
    print(f"\n📏 Index finger tip movement:")
    print(f"   X range: {x_range:.4f}m ({x_range*100:.2f}cm)")
    print(f"   Y range: {y_range:.4f}m ({y_range*100:.2f}cm)")
    print(f"   Z range: {z_range:.4f}m ({z_range*100:.2f}cm)")
    
    # Check if ranges are reasonable (1mm to 1m for hand movements)
    reasonable = all([0.001 < r < 1.0 for r in [x_range, y_range, z_range]])
    
    if not reasonable:
        print("\n(X) COORDINATE RANGES ARE SUSPICIOUS!")
        print("   Expected: 0.001m - 1.0m (1mm - 100cm)")
        if any([r > 1.0 for r in [x_range, y_range, z_range]]):
            print("   (⚠) Some ranges are too large (>1m)")
        if any([r < 0.001 for r in [x_range, y_range, z_range]]):
            print("   (⚠) Some ranges are too small (<1mm)")
    
    # Calculate path length and speed
    distances = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    path_length = np.sum(distances)
    avg_speed = path_length / (len(traj) / 30)
    
    print(f"\n📍 Total path length: {path_length:.4f}m ({path_length*100:.2f}cm)")
    print(f"   Average speed: {avg_speed:.4f}m/s ({avg_speed*100:.2f}cm/s)")
    
    # Check if speed is reasonable
    max_reasonable_speed = 2.0  # 2 m/s = 200 cm/s is fast hand movement
    
    if avg_speed >= max_reasonable_speed:
        print(f"   (X) Speed is too high! ({avg_speed:.2f} m/s > {max_reasonable_speed} m/s)")
    
    # Sample positions
    print(f"\nSample positions (first 3 frames, in meters):")
    for i in range(min(3, len(traj))):
        print(f"   Frame {i}: X={traj[i,0]:.4f}, Y={traj[i,1]:.4f}, Z={traj[i,2]:.4f}")
    
    print("\n" + "=" * 80)
    
    if reasonable and avg_speed < max_reasonable_speed:
        print("(✓) ALL TESTS PASSED - Coordinate system is correct!")
        print("   - Position ranges within expected bounds (1mm-100cm)")
        print("   - Movement speeds are realistic for hand gestures")
    else:
        print("(X) TESTS FAILED - Check coordinate system conversion")
        print("   - Verify mm→m conversion in _umetrack_forward_kinematics()")
        print("   - Expected: ×1000 for input, ÷1000 for output")
    
    print("=" * 80)


if __name__ == "__main__":
    test_coordinate_ranges()
