"""
HOT3D Aria Clip Data Loader

This module provides a clean interface to load hand pose trajectories from HOT3D 
Aria clips for temporal smoothing analysis.

Data Structure:
    - Clips: data/hot3d/train_aria/clip-XXXXXX.tar
    - Format: NNNNNN.hands.json files with UmeTrack hand poses
    - Content: 22 joint angles + wrist transformation matrix

Forward Kinematics:
    Uses official UmeTrack implementation from Facebook Research for accurate
    3D hand keypoint conversion. **UmeTrack is REQUIRED** - the loader will
    raise an error if UmeTrack is not properly installed.

Coordinate System:
    - Input: Wrist transforms in METERS (from HOT3D)
    - UmeTrack Model: Stored in MILLIMETERS (generic_hand_model.json)
    - Output: Keypoint positions in METERS (converted via ×1000 and ÷1000)
    - Expected Range: 0.01-1.0 meters (1-100 cm for typical hand movement)

Setup:
    Run the setup script before using this loader:
    >>> python data/umetrack_integration/setup_umetrack.py

Example:
    >>> loader = AriaClipLoader()
    >>> clip_data = loader.load_clip('clip-000000', max_frames=100)
    >>> trajectory = loader.get_fingertip_trajectory(clip_data, finger='index')
"""

import os
import sys
import tarfile
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

# Fix potential OpenMP/DLL conflicts on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Import official UmeTrack implementation (REQUIRED)
try:
    # Add pytorch3d to path (it's in external/pytorch3d)
    project_root = Path(__file__).parent.parent
    pytorch3d_path = project_root / "external" / "pytorch3d"
    if pytorch3d_path.exists() and str(pytorch3d_path) not in sys.path:
        sys.path.insert(0, str(pytorch3d_path))
    
    # Add UmeTrack to path
    umetrack_path = project_root / "external" / "UmeTrack"
    if not umetrack_path.exists():
        raise ImportError(
            "UmeTrack not found. Please run: python data/umetrack_integration/setup_umetrack.py"
        )
    
    sys.path.insert(0, str(umetrack_path))
    from lib.common.hand import HandModel
    from lib.tracker.video_pose_data import load_hand_model_from_dict
    from lib.common.hand_skinning import skin_landmarks
    import torch
    
except ImportError as e:
    raise ImportError(
        "UmeTrack is required but not installed. "
        "Please run: python data/umetrack_integration/setup_umetrack.py\n"
        f"Error: {e}"
    )


class AriaClipLoader:
    """
    Loader for HOT3D Aria hand pose data with UmeTrack forward kinematics.
    
    This class handles loading hand pose trajectories from HOT3D Aria clips,
    converting UmeTrack joint angles to 3D keypoint positions using official
    forward kinematics implementation.
    
    Attributes:
        data_dir (Path): Root directory for HOT3D data
        aria_dir (Path): Directory containing Aria clip .tar files
        hand_model: UmeTrack hand model for forward kinematics (if available)
    
    Example:
        >>> loader = AriaClipLoader(data_dir="path/to/hot3d")
        >>> clips = loader.list_available_clips()
        >>> data = loader.load_clip(clips[0], max_frames=100)
        >>> trajectory = loader.get_fingertip_trajectory(data, finger='index')
    """
    
    def __init__(self, data_dir=None):
        """
        Initialize the loader.
        
        Args:
            data_dir (str or Path, optional): Path to HOT3D data directory.
                Defaults to data/hot3d relative to project root.
        
        Raises:
            Warning: If Aria data directory is not found.
        """
        if data_dir is None:
            # Default to data/hot3d from project root
            project_root = Path(__file__).parent.parent
            data_dir = project_root / "data" / "hot3d"
        
        self.data_dir = Path(data_dir)
        self.aria_dir = self.data_dir / "train_aria"
        
        # Load UmeTrack hand model (REQUIRED)
        self._load_hand_model()
    
    def _load_hand_model(self):
        """Load UmeTrack hand model from external/UmeTrack/dataset/."""
        project_root = Path(__file__).parent.parent
        hand_model_path = (
            project_root / "external" / "UmeTrack" / 
            "dataset" / "generic_hand_model.json"
        )
        
        if not hand_model_path.exists():
            raise FileNotFoundError(
                f"Hand model not found at {hand_model_path}\n"
                "Please run: python data/umetrack_integration/setup_umetrack.py"
            )
        
        with open(hand_model_path, 'r') as f:
            hand_model_dict = json.load(f)
        self.hand_model = load_hand_model_from_dict(hand_model_dict)
    
    def list_available_clips(self):
        """
        Get list of available Aria clips in the data directory.
        
        Returns:
            list[str]: Sorted list of clip names (e.g., ['clip-000000', 'clip-000001'])
        """
        if not self.aria_dir.exists():
            return []
        
        clips = []
        for file in sorted(self.aria_dir.glob("*.tar")):
            clip_name = file.stem  # Get filename without .tar extension
            clips.append(clip_name)
        
        return clips
    
    def load_clip(self, clip_name, max_frames=None):
        """
        Load hand pose trajectory from an Aria clip.
        
        Extracts UmeTrack hand poses from a .tar archive and converts joint angles
        to 3D keypoint positions using forward kinematics.
        
        Args:
            clip_name (str): Name of clip (e.g., 'clip-000000')
            max_frames (int, optional): Maximum number of frames to load.
                If None, loads all available frames.
        
        Returns:
            dict: Clip data containing:
                - keypoints (np.ndarray): Shape (T, 21, 3) - 3D hand landmarks
                - clip_name (str): Name of the loaded clip
                - num_frames (int): Number of frames loaded
                - fps (int): Frame rate (30 fps for HOT3D)
        
        Raises:
            FileNotFoundError: If clip file doesn't exist
            ValueError: If no valid hand pose data found in clip
        """
        tar_path = self.aria_dir / f"{clip_name}.tar"
        
        if not tar_path.exists():
            raise FileNotFoundError(f"Clip not found: {tar_path}")
        
        keypoints_list = []
        
        # Open tar file and extract hand pose data
        with tarfile.open(tar_path, 'r') as tar:
            # Find all hand pose files (format: NNNNNN.hands.json)
            members = [m for m in tar.getmembers() if m.name.endswith('.hands.json')]
            members = sorted(members, key=lambda x: x.name)
            
            if max_frames:
                members = members[:max_frames]
            
            for member in members:
                try:
                    # Extract and parse JSON
                    file = tar.extractfile(member)
                    if file is None:
                        continue
                    
                    data = json.load(file)
                    
                    # Extract left hand pose (UmeTrack format)
                    if 'left' in data and 'umetrack_pose' in data['left']:
                        umetrack_data = data['left']['umetrack_pose']
                        
                        # UmeTrack provides joint angles + wrist transformation
                        if 'joint_angles' in umetrack_data:
                            angles = umetrack_data['joint_angles']
                            wrist_transform = umetrack_data.get('T_world_from_wrist', None)
                            
                            if len(angles) == 22:
                                keypoints = self._angles_to_keypoints(angles, wrist_transform)
                                keypoints_list.append(keypoints)
                
                except Exception:
                    # Skip frames with errors
                    continue
        
        if len(keypoints_list) == 0:
            raise ValueError(f"No valid hand pose data found in {clip_name}")
        
        # Convert to numpy array
        keypoints_array = np.array(keypoints_list)  # Shape: (T, 21, 3)
        
        return {
            'keypoints': keypoints_array,
            'clip_name': clip_name,
            'num_frames': len(keypoints_array),
            'fps': 30  # HOT3D is recorded at 30 fps
        }
    
    def _angles_to_keypoints(self, joint_angles, wrist_transform=None):
        """
        Convert UmeTrack joint angles to 3D keypoint positions.
        
        Uses official UmeTrack forward kinematics.
        
        Args:
            joint_angles (list): 22 UmeTrack joint angles
            wrist_transform (dict, optional): Wrist pose with keys:
                - 'quaternion_wxyz': Rotation as quaternion [w, x, y, z]
                - 'translation_xyz': Position in meters [x, y, z]
        
        Returns:
            np.ndarray: Shape (21, 3) - 3D landmark positions in meters
        """
        return self._umetrack_forward_kinematics(joint_angles, wrist_transform)
    
    def _umetrack_forward_kinematics(self, joint_angles, wrist_transform):
        """
        Official UmeTrack forward kinematics implementation.
        
        Converts joint angles to 3D landmark positions using proper kinematic
        chain and linear blend skinning. Handles millimeter to meter conversion.
        
        Args:
            joint_angles (list): 22 UmeTrack joint angles
            wrist_transform (dict): Wrist pose (quaternion_wxyz, translation_xyz)
        
        Returns:
            np.ndarray: Shape (21, 3) - Landmark positions in meters
        
        Note:
            UmeTrack hand model is in millimeters, so we convert:
            - Input: meters → millimeters (×1000)
            - Output: millimeters → meters (÷1000)
        """
        # Build 4x4 wrist transformation matrix
        wrist_xf = np.eye(4, dtype=np.float32)
        
        if wrist_transform:
            # Convert quaternion (w,x,y,z) to rotation matrix
            quat = wrist_transform['quaternion_wxyz']
            quat_xyzw = [quat[1], quat[2], quat[3], quat[0]]  # Reorder for scipy
            wrist_xf[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
            
            # Set translation (convert from meters to millimeters for UmeTrack)
            wrist_xf[:3, 3] = np.array(wrist_transform['translation_xyz']) * 1000.0
        
        # Convert to torch tensors
        joint_angles_tensor = torch.from_numpy(np.array(joint_angles, dtype=np.float32))
        wrist_xf_tensor = torch.from_numpy(wrist_xf)
        
        # Use official UmeTrack forward kinematics (output in millimeters)
        landmarks_mm = skin_landmarks(
            self.hand_model,
            joint_angles_tensor,
            wrist_xf_tensor
        )
        
        # Convert from millimeters to meters for consistent units
        landmarks_m = landmarks_mm.numpy() / 1000.0  # Shape: (21, 3)
        
        return landmarks_m
    
    def get_fingertip_trajectory(self, clip_data, finger='index'):
        """
        Extract a specific fingertip trajectory for analysis.
        
        Args:
            clip_data (dict): Dictionary returned by load_clip()
            finger (str): Finger name - one of:
                'thumb', 'index', 'middle', 'ring', 'pinky'
        
        Returns:
            np.ndarray: Shape (T, 3) - 3D positions over time
        
        Raises:
            ValueError: If invalid finger name provided
        """
        keypoints = clip_data['keypoints']
        
        # Fingertip indices in UmeTrack 21-landmark format
        fingertip_indices = {
            'thumb': 4,    # Thumb tip
            'index': 8,    # Index finger tip
            'middle': 12,  # Middle finger tip
            'ring': 16,    # Ring finger tip
            'pinky': 20    # Pinky tip
        }
        
        if finger not in fingertip_indices:
            raise ValueError(
                f"Invalid finger: {finger}. "
                f"Choose from {list(fingertip_indices.keys())}"
            )
        
        idx = fingertip_indices[finger]
        
        # Handle both 21-landmark (UmeTrack) and 22-joint formats
        if keypoints.shape[1] >= idx + 1:
            trajectory = keypoints[:, idx, :]  # Shape: (T, 3)
        else:
            trajectory = keypoints[:, min(idx, keypoints.shape[1]-1), :]
        
        return trajectory
    
    def get_wrist_trajectory(self, clip_data):
        """
        Extract wrist trajectory (landmark 0).
        
        Args:
            clip_data (dict): Dictionary returned by load_clip()
        
        Returns:
            np.ndarray: Shape (T, 3) - Wrist 3D positions over time
        """
        keypoints = clip_data['keypoints']
        return keypoints[:, 0, :]


def load_aria_clip(clip_name, data_dir=None, max_frames=None):
    """
    Quick function to load an Aria clip without creating a loader instance.
    
    Args:
        clip_name (str): Name of clip (e.g., 'clip-000000')
        data_dir (str or Path, optional): Path to HOT3D data directory
        max_frames (int, optional): Maximum frames to load
    
    Returns:
        dict: Clip data with keypoints, clip_name, num_frames, fps
    
    Example:
        >>> clip = load_aria_clip('clip-000000', max_frames=100)
        >>> trajectory = clip['keypoints'][:, 8, :]  # Index finger tip
    """
    loader = AriaClipLoader(data_dir)
    return loader.load_clip(clip_name, max_frames)
