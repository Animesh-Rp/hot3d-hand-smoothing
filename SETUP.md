# Setup Guide - HOT3D Hand Smoothing

Complete installation and setup instructions.

## Prerequisites

- Python 3.10 or higher
- Conda (recommended) or virtualenv
- Git
- ~5 GB disk space for sample data
- ~2 GB for full dependencies (PyTorch)

## Installation Steps

### 1. Clone Repository

```bash
git clone https://github.com/Animesh-Rp/hot3d-hand-smoothing.git
cd hot3d-hand-smoothing
```

### 2. Create Python Environment

**Option A: Using Conda (Recommended)**

```bash
conda create -n hand-smooth python=3.10
conda activate hand-smooth
```

**Option B: Using venv**

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup UmeTrack (REQUIRED)

```bash
python data/umetrack_integration/setup_umetrack.py
```

**What this does:**

- Clones UmeTrack repository to `external/UmeTrack/`
- Clones PyTorch3D dependency to `external/pytorch3d/`
- Verifies hand model file exists (`generic_hand_model.json`)
- Tests forward kinematics conversion

**Why UmeTrack is Required:**

- HOT3D data contains 22 joint angles (NOT 3D keypoints)
- UmeTrack performs forward kinematics: angles → 21 3D landmarks
- Without UmeTrack, the data loader will fail to import

### 5. Download Sample Data

```bash
python data/download_data.py
```

This downloads ~5 GB of HOT3D Project Aria clips from HuggingFace.

**What it downloads:**

- 50 sample clips from HOT3D dataset
- Each clip: RGB video + hand pose JSON files
- Format: `.tar` archives with metadata

### 6. Verify Installation

```bash
# Run tests
python tests/test_data_loader.py

# Expected output: 9/9 tests passing (✓)
```

### 7. Launch Demo Notebook

```bash
jupyter notebook demo_notebook.ipynb
```

## Troubleshooting

### PyTorch Installation Issues

If torch installation fails, install manually:

```bash
# CPU version (smaller, faster install)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# GPU version (if you have CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### UmeTrack Setup Fails

If `setup_umetrack.py` fails:

1. **Check internet connection** for git cloning
2. **Manually clone repositories:**
   ```bash
   mkdir -p external
   cd external
   git clone https://github.com/facebookresearch/UmeTrack.git
   git clone https://github.com/facebookresearch/pytorch3d.git
   cd ..
   ```
3. **Verify hand model exists:**
   ```bash
   ls external/UmeTrack/dataset/generic_hand_model.json
   ```
4. **Test import:**
   ```bash
   python -c "from utils.data_loader import AriaClipLoader; print('Success!')"
   ```

**Note:** UmeTrack is REQUIRED. The data loader will not work without it.

### Import Errors

If you get import errors:

```bash
# Add project to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/hot3d-hand-smoothing"
```

### Data Download Fails

If HuggingFace download fails:

1. Check internet connection
2. Try manual download from [HOT3D dataset page](https://facebookresearch.github.io/hot3d/)
3. Place `.tar` files in `data/hot3d/train_aria/`

## Testing Your Setup

Run this quick test in Python:

```python
# Test imports
from smoothing import SavitzkyGolayFilter, OneEuroFilter
from utils.data_loader import AriaClipLoader
import numpy as np

# Test data loader
loader = AriaClipLoader()
clips = loader.list_available_clips()
print(f"Found {len(clips)} clips")

# Test filters
trajectory = np.random.randn(100, 3)  # Dummy data
sg_filter = SavitzkyGolayFilter()
smoothed = sg_filter.apply(trajectory)
print(f"Smoothing works! Input shape: {trajectory.shape}, Output shape: {smoothed.shape}")
print("(✓) Setup complete!")
```

## Next Steps

1. **Explore the demo** - `jupyter notebook demo_notebook.ipynb`
2. **Check documentation** - See [README.md](README.md) for usage examples
3. **Review technical details** - See `docs/technical-notes.md`

## Common Issues

**OpenMP Warnings (MacOS/Linux):**

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

**Force CPU Mode (no GPU):**

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Module Not Found:**

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

---

## Quick Setup (Copy-Paste)

```bash
git clone https://github.com/Animesh-Rp/hot3d-hand-smoothing.git
cd hot3d-hand-smoothing
conda create -n hand-smooth python=3.10 -y
conda activate hand-smooth
pip install -r requirements.txt
python data/umetrack_integration/setup_umetrack.py
python data/download_data.py
python tests/test_data_loader.py
jupyter notebook demo_notebook.ipynb
```
