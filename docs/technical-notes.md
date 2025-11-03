# Technical Notes

Implementation details for HOT3D data format, smoothing algorithms, and quality metrics.

## Dataset: HOT3D (Hand and Object Tracking in 3D)

### Overview

- **Source:** BOP Benchmark @ HuggingFace (`bop-benchmark/hot3d`)
- **Devices:** Project Aria glasses (30 FPS) - same as EgoZero
- **Format:** 22 joint angles + wrist transform → 21 3D keypoints via forward kinematics

### Data Format

**File Structure:**

```
clip-XXXXXX.tar (compressed archive, ~100MB)
├── NNNNNN.hands.json       # Hand pose per frame
├── NNNNNN.objects.json     # Object 3D bounding boxes
├── NNNNNN.cameras.json     # Camera calibration
├── NNNNNN.image_214-1.jpg  # RGB camera (1408×1408)
├── NNNNNN.image_1201-1.jpg # SLAM left (640×480)
└── NNNNNN.image_1201-2.jpg # SLAM right (640×480)
```

**What We Use:**

- Only `.hands.json` files (22 joint angles + wrist transform)
- 50 clips × 150 frames @ 30 FPS for batch validation

**Important - Current Smoothing Scope:**

This project currently smooths **ONE fingertip trajectory per clip** (default: index finger), NOT all 21 joints simultaneously.

**Why:**

- Focus on task-relevant joint (fingertip for manipulation tasks)
- Index fingertip has highest jitter (furthest from base, most articulated)
- Simpler analysis and visualization

**Batch Results Context:**

- Reported metrics (33.01% / 66.10% jitter reduction) are based on **index fingertip only**
- Averaged across 50 clips × 1 fingertip = 50 trajectories
- NOT 50 clips × 21 joints = 1,050 trajectories

**To Smooth All Joints:**

```python
# Current: smooth one fingertip
traj = loader.get_fingertip_trajectory(clip_data, finger='index')  # (T, 3)
smoothed = filter.apply(traj)

# To smooth all 21 joints
keypoints = clip_data['keypoints']  # (T, 21, 3)
smoothed_keypoints = np.zeros_like(keypoints)
for joint in range(21):
    smoothed_keypoints[:, joint, :] = filter.apply(keypoints[:, joint, :])
```

## Hand Pose Format (UmeTrack Model)

### JSON Structure

Each `.hands.json` contains:

```json
{
  "left": {
    "umetrack_pose": {
      "joint_angles": [θ₁, θ₂, ..., θ₂₂],  // 22 rotation angles (radians)
      "T_world_from_wrist": [[...], ...],   // 4×4 transformation matrix
      "confidence": 0.95                     // Tracking confidence (0-1)
    }
  },
  "right": { /* same structure */ }
}
```

### Joint Structure (22 Joints)

```
Joint Index | Name | Description
------------|------|-------------
0           | Wrist | Base of hand
1-4         | Thumb | Base → Tip (4 segments)
5-8         | Index | Base → Tip (4 segments)
9-12        | Middle | Base → Tip (4 segments)
13-16       | Ring | Base → Tip (4 segments)
17-20       | Pinky | Base → Tip (4 segments)
21          | Palm | Palm center
```

### Coordinate System

- **Origin:** Aria device center (glasses)
- **X-axis:** Right (+) / Left (-)
- **Y-axis:** Down (+) / Up (-)
- **Z-axis:** Forward (+) / Backward (-)
- **Units:** Meters

### Forward Kinematics (Joint Angles → 3D Keypoints)

UmeTrack converts 22 joint angles to 21 3D keypoint positions:

1. Start with wrist transform `T_world_from_wrist`
2. Apply rotations sequentially through kinematic chain
3. Use standard bone lengths (~0.04m per segment)
4. Output: 21 landmarks (x, y, z) in meters

**Implementation:** See `utils/data_loader.py` (uses UmeTrack's `HandModel`)

## Smoothing Metrics Explained

### 1. Jerk (3rd Derivative) - Primary Metric

**Definition:** `j(t) = d³position/dt³` (rate of change of acceleration)

**Why it matters:**

- Human motion: LOW jerk (smooth)
- Noisy tracking: HIGH jerk (erratic)
- Robot control: Low jerk = stable motion

**Results:**

- Savitzky-Golay: 33.01% ± 8.58% reduction
- One Euro: 66.10% ± 6.16% reduction

### 2. Smoothness Index

**Definition:** `SI = std(velocity) / mean(velocity)`

**Interpretation:** < 0.2 = smooth, > 0.3 = jittery

## Smoothing Algorithms

### Savitzky-Golay Filter

**Method:** Fits polynomial (degree K) to sliding window (length N)

**Parameters:** `window_length=9, polyorder=3`

**Pros:**

- Shape-preserving (keeps peaks/valleys)
- Deterministic, simple
- Good for offline batch processing

**Cons:**

- Fixed window (not adaptive)
- Edge effects at boundaries

**Results:** 33.01% ± 8.58% jitter reduction

### One Euro Filter

**Method:** Adaptive exponential smoothing (velocity-based cutoff adjustment)

**Parameters:** `freq=30, mincutoff=1.0, beta=0.007`

**Pros:**

- Adaptive to speed (fast motion = less smoothing)
- Low latency (real-time capable)
- No lookahead required

**Cons:**

- Complex tuning
- Sensitive to initialization

**Results:** 66.10% ± 6.16% jitter reduction

## Jitter Sources

**Main causes:**

1. **Occlusions** - hands overlap, objects block view
2. **Motion blur** - fast movements reduce tracking accuracy
3. **Depth ambiguity** - single RGB camera (no stereo)
4. **ML uncertainty** - neural network prediction noise
5. **Quantization** - float precision limits

**Most affected:** Index fingertip (furthest from base, most articulated, smallest target)

## Evaluation Metrics

**Jitter Reduction:** `(jerk_raw - jerk_smoothed) / jerk_raw × 100%` (higher = better)

**Trajectory Deviation:** `mean(||smoothed - raw||)` (lower = better, target: <5mm)

**Path Efficiency:** `straight_distance / path_length` (smoothed should be similar to raw)

## Parameter Guidelines

**Savitzky-Golay:**

- Window: 7-9 frames optimal for 30 FPS
- Too small (3-5) = insufficient smoothing
- Too large (13+) = over-smoothing

**One Euro:**

- `mincutoff`: 0.5-1.5 optimal
- Too low = sluggish, too high = insufficient smoothing

**When to use:**

- **Savitzky-Golay:** Offline batch processing, consistent speeds
- **One Euro:** Real-time, variable speeds, low latency

## See Also

- [README.md](../README.md) - Quick start
- [egozero-integration-analysis.md](egozero-integration-analysis.md) - Robot learning integration
- [HOT3D Dataset](https://huggingface.co/datasets/bop-benchmark/hot3d)
- [Project Aria](https://www.projectaria.com/)
- Code docstrings - Implementation details
