"""
HOT3D Aria Clips Downloader

Downloads sample Aria clips from the HOT3D dataset hosted on HuggingFace.
This script fetches only the clips needed for the smoothing demo to minimize
download size.

Dataset:
    Repository: bop-benchmark/hot3d (HuggingFace)
    Files: train_aria/clip-XXXXXX.tar files containing hand pose sequences
    Size: ~50-100 MB for 5 clips

Usage:
    cd G:\Research\EgoZero\hot3d-hand-smoothing\data
    python download_data.py
    
Output:
    data/hot3d/train_aria/clip-XXXXXX.tar files
"""

import os
from pathlib import Path
from huggingface_hub import hf_hub_download
import json


def download_aria_clips(num_clips=5):
    """
    Download sample Aria clips from HOT3D dataset.
    
    Args:
        num_clips (int): Number of clips to download. Default: 5
        
    Returns:
        bool: True if download successful, False otherwise
    """
    print("=" * 70)
    print(" HOT3D Aria Clips Downloader")
    print("=" * 70)
    
    # Setup directories - use absolute path based on script location
    script_dir = Path(__file__).parent.resolve()  # Get directory of this script
    data_dir = script_dir / "hot3d"
    aria_dir = data_dir / "train_aria"
    aria_dir.mkdir(parents=True, exist_ok=True)
    
    # Enable fast transfer
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    
    print(f"\n Data directory: {data_dir.absolute()}")
    print(f" Aria clips will be saved to: {aria_dir.absolute()}")
    
    # Step 1: Download clip metadata
    print("\n" + "=" * 70)
    print("Step 1: Downloading clip metadata...")
    print("=" * 70)
    
    try:
        clip_defs_path = hf_hub_download(
            repo_id="bop-benchmark/hot3d",
            filename="clip_definitions.json",
            local_dir=str(data_dir),
            repo_type="dataset",
            force_download=False  # Use cache if available
        )
        print(f"(✓) Downloaded clip definitions to: {clip_defs_path}")
        
        clip_splits_path = hf_hub_download(
            repo_id="bop-benchmark/hot3d",
            filename="clip_splits.json",
            local_dir=str(data_dir),
            repo_type="dataset",
            force_download=False
        )
        print(f"(✓) Downloaded clip splits to: {clip_splits_path}")
        
    except Exception as e:
        print(f"(X) Error downloading metadata: {e}")
        return False
    
    # Step 2: Load metadata and find Aria clips
    print("\n" + "=" * 70)
    print("Step 2: Finding Aria clips...")
    print("=" * 70)
    
    try:
        with open(clip_defs_path, 'r') as f:
            clip_defs = json.load(f)
        
        # Find Aria clips
        aria_clips = []
        for clip_id, clip_info in clip_defs.items():
            if clip_info.get('device') == 'Aria':
                aria_clips.append(clip_id)
        
        print(f" Found {len(aria_clips)} Aria clips in dataset")
        print(f" Will download first {min(num_clips, len(aria_clips))} clips")
        
        # Select clips to download
        clips_to_download = aria_clips[:num_clips]
        
    except Exception as e:
        print(f"(X) Error reading metadata: {e}")
        return False
    
    # Step 3: Download each clip
    print("\n" + "=" * 70)
    print("Step 3: Downloading Aria clips...")
    print("=" * 70)
    
    downloaded_clips = []
    
    for i, clip_id in enumerate(clips_to_download, 1):
        # Convert clip ID to 6-digit padded format (matching HuggingFace naming)
        # clip_id from JSON is a string like "1849", needs to be "001849"
        clip_name = f"clip-{int(clip_id):06d}"
        
        print(f"\n[{i}/{len(clips_to_download)}] Downloading {clip_name}.tar...")
        
        try:
            # Check if already exists
            local_path = aria_dir / f"{clip_name}.tar"
            if local_path.exists():
                print(f"   [SKIP] Already exists, skipping download")
                downloaded_clips.append(clip_name)
                continue
            
            # Download from HuggingFace
            clip_path = hf_hub_download(
                repo_id="bop-benchmark/hot3d",
                filename=f"train_aria/{clip_name}.tar",
                local_dir=str(data_dir),
                repo_type="dataset"
            )
            
            file_size_mb = Path(clip_path).stat().st_size / (1024 * 1024)
            print(f"   (✓) Downloaded successfully! ({file_size_mb:.1f} MB)")
            downloaded_clips.append(clip_name)
            
        except Exception as e:
            print(f"   (X) Failed to download: {str(e)[:100]}")
            continue
    
    # Summary
    print("\n" + "=" * 70)
    print(" Download Summary")
    print("=" * 70)
    
    if downloaded_clips:
        print(f"(✓) Successfully downloaded {len(downloaded_clips)} clips:")
        for clip_name in downloaded_clips:
            local_path = aria_dir / f"{clip_name}.tar"
            if local_path.exists():
                size_mb = local_path.stat().st_size / (1024 * 1024)
                print(f"   • {clip_name}.tar ({size_mb:.1f} MB)")
        
        total_size = sum((aria_dir / f"{c}.tar").stat().st_size 
                        for c in downloaded_clips 
                        if (aria_dir / f"{c}.tar").exists())
        total_size_mb = total_size / (1024 * 1024)
        
        print(f"\n Total size: {total_size_mb:.1f} MB")
        print(f" Location: {aria_dir.absolute()}")
        
        print("\n(✓) Download complete! Ready to run demo notebook.")
        return True
    else:
        print("(X) No clips were downloaded successfully.")
        return False


def verify_downloads():
    """
    Verify that downloaded clips are accessible and valid.
    
    Returns:
        bool: True if verification successful, False otherwise
    """
    print("\n" + "=" * 70)
    print("Verifying Downloads")
    print("=" * 70)
    
    # Use absolute path based on script location
    script_dir = Path(__file__).parent.resolve()
    aria_dir = script_dir / "hot3d" / "train_aria"
    
    if not aria_dir.exists():
        print("(X) Aria directory not found!")
        return False
    
    tar_files = list(aria_dir.glob("*.tar"))
    
    if not tar_files:
        print("(X) No .tar files found in aria directory!")
        return False
    
    print(f"(✓) Found {len(tar_files)} clip files:")
    
    import tarfile
    for tar_file in tar_files[:5]:  # Check first 5
        try:
            with tarfile.open(tar_file, 'r') as tar:
                members = tar.getmembers()
                hands_files = [m for m in members if 'hands.json' in m.name]
                
                size_mb = tar_file.stat().st_size / (1024 * 1024)
                print(f"   • {tar_file.name} - {len(hands_files)} frames ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"   (X) {tar_file.name} - Error: {e}")
    
    if len(tar_files) > 5:
        print(f"   ... and {len(tar_files) - 5} more clips")
    
    return True


if __name__ == "__main__":
    print("\n Starting download process...\n")
    
    # Download clips
    success = download_aria_clips(num_clips=50)
    
    if success:
        # Verify downloads
        verify_downloads()
        
        print("\n" + "=" * 70)
        print(" All done! You can now run the demo notebook:")
        print("   1. Open: demo_notebook.ipynb")
        print("   2. Run cells sequentially")
        print("   3. Explore the smoothing results!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("(X) Download failed. Please check your internet connection")
        print("   and try again.")
        print("=" * 70)
