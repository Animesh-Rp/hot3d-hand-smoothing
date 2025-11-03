# UmeTrack Integration

## Why Required

HOT3D stores hand poses as **22 joint angles** only. UmeTrack converts these to 21 3D landmarks via forward kinematics.

**Without UmeTrack:** Data loader fails (no 3D keypoints available).

## Setup

**Automated:**

```bash
python data/umetrack_integration/setup_umetrack.py
```

Clones UmeTrack and pytorch3d to `external/`, verifies hand model.

**Manual (if script fails):**

```bash
mkdir -p external; cd external
git clone https://github.com/facebookresearch/UmeTrack.git
git clone https://github.com/facebookresearch/pytorch3d.git
```

## Verification

```bash
python -c "from utils.data_loader import AriaClipLoader; print('✓ Setup successful')"
```

## Key Files

- `external/UmeTrack/lib/common/hand_skinning.py` - `skin_landmarks()` function
- `external/UmeTrack/dataset/generic_hand_model.json` - Hand skeleton + bone weights

## References

- **UmeTrack GitHub**: https://github.com/facebookresearch/UmeTrack
- **UmeTrack Paper**: https://research.facebook.com/publications/umetrack-unified-multi-view-end-to-end-hand-tracking-for-vr/
- **HOT3D Dataset**: https://hot3d.github.io/
