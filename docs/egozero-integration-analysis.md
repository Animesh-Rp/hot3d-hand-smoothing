# EgoZero Integration Guide

**Repository**: [EgoZero](https://github.com/vliu15/egozero)  
**Purpose**: Integrate validated temporal smoothing for hand trajectories in robot learning

## Problem Statement

**Issue**: EgoZero saves hand keypoints (21 joints @ 30 FPS) without temporal filtering, causing jerky robot motions.

**Validation**: HOT3D testing (same Project Aria hardware, 50 clips, index fingertip):

- **Savitzky-Golay**: 33.01% ± 8.58% jitter reduction
- **One Euro**: 66.10% ± 6.16% jitter reduction

**Why index fingertip?** Fingertips are task-relevant for manipulation and sufficient to prove smoothing effectiveness.

## Current EgoZero State

**Smoothing exists**: `utils/transform_utils.py` has `moving_average_filter()` for camera poses.

**Hand keypoints**: `preprocess.py` saves hand keypoints directly without smoothing.

## Validated Filters

**Savitzky-Golay** (`window_length=9, polyorder=3`) - Offline batch processing

**One Euro** (`freq=30, mincutoff=1.0, beta=0.007`) - Real-time/online processing

## Integration Code

**Approach**: Smooth task-relevant joints (fingertips) - matches validation methodology.

```python
from external.hand_smoothing.smoothing import SavitzkyGolayFilter

sg_filter = SavitzkyGolayFilter(window_length=9, polyorder=3)

# Smooth fingertips (indices: thumb=4, index=8, middle=12, ring=16, pinky=20)
fingertip_indices = [4, 8, 12, 16, 20]
for idx in fingertip_indices:
    fingers_keypoints[:, idx, :] = sg_filter.apply(fingers_keypoints[:, idx, :])
```

**Why fingertips only?**

- Task-relevant for manipulation
- Validated approach (index fingertip: 33-66% jitter reduction)
- Preserves hand structure (avoids kinematic constraint issues)

## Integration Steps

**1. Add as submodule**:

```bash
git submodule add https://github.com/Animesh-Rp/hot3d-hand-smoothing.git external/hand-smoothing
```

**2. Modify `preprocess.py`** (before saving `fingers_keypoints.npy`):

```python
from external.hand_smoothing.smoothing import SavitzkyGolayFilter

# Smooth fingertips
sg_filter = SavitzkyGolayFilter(window_length=9, polyorder=3)
fingertip_indices = [4, 8, 12, 16, 20]
for idx in fingertip_indices:
    fingers_keypoints[:, idx, :] = sg_filter.apply(fingers_keypoints[:, idx, :])

np.save(os.path.join(save_dir, "fingers_keypoints.npy"), np.array(fingers_keypoints))
```

**3. Optional CLI argument**:

```python
parser.add_argument("--smooth_hands", action="store_true",
                   help="Apply temporal smoothing to hand keypoints")
```

## Summary

**Validation**: 50 HOT3D clips (Project Aria, 30 FPS) show 33-66% jitter reduction on index fingertip.

**Integration**: Smooth fingertips only (task-relevant joints) using validated filters.

**Expected Impact**: Smoother robot trajectories, reduced noise in training data, better task execution.

**Hardware Compatibility**: Same Project Aria sensor (30 FPS) ensures direct applicability to EgoZero.
