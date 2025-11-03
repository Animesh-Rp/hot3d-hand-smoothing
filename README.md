# HOT3D Hand Smoothing

Temporal smoothing filters for reducing jitter in 3D hand tracking data from the HOT3D egocentric dataset (Project Aria glasses).

## Overview

This project compares temporal smoothing algorithms to improve hand pose tracking quality for downstream applications like robot learning and gesture recognition.

**Methods Compared:**

- Savitzky-Golay Filter (polynomial smoothing)
- One Euro Filter (adaptive low-pass filter)

**Dataset:** HOT3D - Hand tracking data from Project Aria smart glasses (30 FPS, 50 clips for batch validation)

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Animesh-Rp/hot3d-hand-smoothing.git
cd hot3d-hand-smoothing

# 2. Create environment and install
conda create -n hand-smooth python=3.10
conda activate hand-smooth
pip install -r requirements.txt

# 3. Setup UmeTrack (REQUIRED - for accurate 3D hand poses)
python data/umetrack_integration/setup_umetrack.py

# 4. Download sample data (50 clips for batch analysis)
python data/download_data.py

# 5. Run the demo notebook
jupyter notebook demo_notebook.ipynb
```

**Note:** UmeTrack setup is **required** - HOT3D data contains joint angles that need forward kinematics conversion to 3D keypoints.

**For detailed installation instructions, troubleshooting, and setup options, see [`SETUP.md`](SETUP.md)**

## Usage

Import and apply smoothing to your hand tracking data:

```python
from smoothing import SavitzkyGolayFilter, OneEuroFilter
from utils.data_loader import AriaClipLoader

# Load data
loader = AriaClipLoader()
clip_data = loader.load_clip("clip-000000")
trajectory = loader.get_fingertip_trajectory(clip_data, finger='index')  # Shape: (frames, 3)

# Apply Savitzky-Golay (offline batch processing)
sg_filter = SavitzkyGolayFilter(window_length=9, polyorder=3)
smoothed = sg_filter.apply(trajectory)

# Or One Euro (real-time / online processing)
oe_filter = OneEuroFilter(freq=30.0, mincutoff=1.0, beta=0.007)
smoothed = oe_filter.apply(keypoints)
```

**For integration with EgoZero robot learning, see [`docs/egozero-integration-analysis.md`](docs/egozero-integration-analysis.md)**

## Key Results

**Batch Processing Results (50 clips, 150 frames each):**

- **Savitzky-Golay Filter:** 33.01% ± 8.58% jitter reduction
- **One Euro Filter:** 66.10% ± 6.16% jitter reduction
- **Smooth trajectories** while preserving motion dynamics
- **Production-ready code** with comprehensive documentation

**Note:** Results based on index fingertip trajectories (1 per clip). See [technical-notes.md](docs/technical-notes.md) for details on smoothing all 21 joints.

## Documentation

- **[SETUP.md](SETUP.md)** - Installation, troubleshooting, requirements
- **[demo_notebook.ipynb](demo_notebook.ipynb)** - Interactive tutorial
- **[docs/egozero-integration-analysis.md](docs/egozero-integration-analysis.md)** - Integration with EgoZero robot learning
- **[docs/technical-notes.md](docs/technical-notes.md)** - Implementation details

## License

MIT License. This project integrates:

- **UmeTrack** (Meta) - Hand model and forward kinematics
- **HOT3D Dataset** - Hand-object tracking data

## Citation

If you use this work, please cite:

```bibtex
@misc{hot3d-hand-smoothing,
  author = {Animesh},
  title = {Temporal Smoothing for HOT3D Hand Tracking},
  year = {2025},
  url = {https://github.com/Animesh-Rp/hot3d-hand-smoothing}
}
```
