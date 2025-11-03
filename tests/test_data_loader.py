"""
Tests for AriaClipLoader data loading functionality.

This module contains comprehensive tests for the HOT3D Aria clip loader,
validating data loading, keypoint extraction, and trajectory generation.

Usage:
    python -m pytest tests/test_data_loader.py
    python tests/test_data_loader.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.data_loader import AriaClipLoader


def test_loader_initialization():
    """Test that loader initializes with default data directory."""
    loader = AriaClipLoader()
    assert loader.data_dir is not None
    assert loader.aria_dir is not None


def test_list_available_clips():
    """Test that loader can find available clips."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    assert isinstance(clips, list), "Should return a list"
    assert len(clips) > 0, "Should find at least one clip"
    
    # Check clip naming format
    for clip in clips:
        assert clip.startswith('clip-'), f"Clip name should start with 'clip-': {clip}"
    
    return clips


def test_load_clip_basic():
    """Test basic clip loading functionality."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    # Load first clip with limited frames
    clip_data = loader.load_clip(clips[0], max_frames=5)
    
    # Verify returned data structure
    assert isinstance(clip_data, dict), "Should return a dictionary"
    assert 'keypoints' in clip_data, "Should contain 'keypoints' key"
    assert 'clip_name' in clip_data, "Should contain 'clip_name' key"
    assert 'num_frames' in clip_data, "Should contain 'num_frames' key"
    assert 'fps' in clip_data, "Should contain 'fps' key"
    
    return clip_data


def test_keypoints_shape():
    """Test that keypoints have correct shape."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    max_frames = 5
    clip_data = loader.load_clip(clips[0], max_frames=max_frames)
    keypoints = clip_data['keypoints']
    
    # Check shape - UmeTrack outputs 21 landmarks
    assert keypoints.shape[0] == max_frames, f"Should have {max_frames} frames"
    assert keypoints.shape[1] == 21, "Should have 21 landmarks (UmeTrack format)"
    assert keypoints.shape[2] == 3, "Should have 3 coordinates (X, Y, Z)"


def test_keypoints_values():
    """Test that keypoints contain reasonable values."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    clip_data = loader.load_clip(clips[0], max_frames=5)
    keypoints = clip_data['keypoints']
    
    # Check that values are not all zeros
    assert not np.all(keypoints == 0), "Keypoints should not be all zeros"
    
    # Check that values are finite
    assert np.all(np.isfinite(keypoints)), "All keypoints should be finite"
    
    # Check reasonable range (should be < 1000m in world coordinates)
    all_positions = keypoints.reshape(-1, 3)
    assert np.all(np.abs(all_positions) < 1000), "Keypoint values should be reasonable (<1000m)"


def test_fingertip_trajectory():
    """Test fingertip trajectory extraction for all fingers."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    clip_data = loader.load_clip(clips[0], max_frames=10)
    fingers = ['thumb', 'index', 'middle', 'ring', 'pinky']
    
    for finger in fingers:
        traj = loader.get_fingertip_trajectory(clip_data, finger=finger)
        
        # Check shape
        assert traj.shape[0] == clip_data['num_frames'], f"{finger}: Should match num_frames"
        assert traj.shape[1] == 3, f"{finger}: Should have 3 coordinates"
        
        # Check values are finite
        assert np.all(np.isfinite(traj)), f"{finger}: All values should be finite"


def test_wrist_trajectory():
    """Test wrist trajectory extraction."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    clip_data = loader.load_clip(clips[0], max_frames=10)
    wrist_traj = loader.get_wrist_trajectory(clip_data)
    
    # Check shape
    assert wrist_traj.shape[0] == clip_data['num_frames'], "Should match num_frames"
    assert wrist_traj.shape[1] == 3, "Should have 3 coordinates"
    
    # Check values are finite
    assert np.all(np.isfinite(wrist_traj)), "All values should be finite"


def test_multiple_clips():
    """Test loading multiple clips sequentially."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if len(clips) < 2:
        print("(!)  Need at least 2 clips for this test")
        return
    
    # Load first 2 clips
    for clip_name in clips[:2]:
        clip_data = loader.load_clip(clip_name, max_frames=3)
        assert clip_data['clip_name'] == clip_name
        assert clip_data['keypoints'].shape[0] == 3


def test_invalid_finger_name():
    """Test that invalid finger names raise ValueError."""
    loader = AriaClipLoader()
    clips = loader.list_available_clips()
    
    if not clips:
        print("(!)  No clips available for testing")
        return
    
    clip_data = loader.load_clip(clips[0], max_frames=5)
    
    try:
        loader.get_fingertip_trajectory(clip_data, finger='invalid_finger')
        assert False, "Should raise ValueError for invalid finger name"
    except ValueError as e:
        assert "Invalid finger" in str(e)


def run_all_tests():
    """Run all tests in sequence and report results."""
    print("=" * 70)
    print("Running AriaClipLoader Tests")
    print("=" * 70)
    print()
    
    tests = [
        ("Loader Initialization", test_loader_initialization),
        ("List Available Clips", test_list_available_clips),
        ("Load Clip Basic", test_load_clip_basic),
        ("Keypoints Shape", test_keypoints_shape),
        ("Keypoints Values", test_keypoints_values),
        ("Fingertip Trajectory", test_fingertip_trajectory),
        ("Wrist Trajectory", test_wrist_trajectory),
        ("Multiple Clips", test_multiple_clips),
        ("Invalid Finger Name", test_invalid_finger_name),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            print(f" Test: {test_name}")
            print("-" * 70)
            test_func()
            print(f"(✓) PASSED\n")
            passed += 1
        except AssertionError as e:
            print(f"(X) FAILED: {e}\n")
            failed += 1
        except Exception as e:
            print(f"(X) ERROR: {e}\n")
            failed += 1
    
    print("=" * 70)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 70)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
