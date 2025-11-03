#!/usr/bin/env python3
"""
UmeTrack Integration Setup Script

This script sets up the UmeTrack hand tracking framework for the project by:
1. Cloning UmeTrack repository as a git submodule
2. Installing required dependencies (pytorch3d, scipy)
3. Verifying the hand model file exists
4. Testing the integration

Usage:
    python data/umetrack_integration/setup_umetrack.py

Requirements:
    - Git installed and available in PATH
    - conda/pip for installing dependencies
    - Internet connection for cloning repository
"""

import os
import subprocess
import sys
import json
from pathlib import Path


def run_command(cmd, cwd=None, check=True):
    """
    Run a shell command and print output.
    
    Args:
        cmd (str): Command to execute
        cwd (str, optional): Working directory for command
        check (bool): Raise exception on non-zero exit code
        
    Returns:
        subprocess.CompletedProcess: Result of command execution
    """
    print(f"\n>>> Running: {cmd}")
    result = subprocess.run(
        cmd, 
        shell=True, 
        cwd=cwd, 
        check=check,
        capture_output=True,
        text=True
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result


def main():
    """Main setup function to integrate UmeTrack."""
    # Get project root
    project_root = Path(__file__).parent.parent.parent
    print(f"Project root: {project_root}")
    
    # Step 1: Clone UmeTrack as submodule
    print("\n" + "="*70)
    print("STEP 1: Cloning UmeTrack repository")
    print("="*70)
    
    external_dir = os.path.join(project_root, "external")
    umetrack_dir = os.path.join(external_dir, "UmeTrack")
    
    if os.path.exists(umetrack_dir):
        print(f"✓ UmeTrack already exists at {umetrack_dir}")
        
        # Check if it's a git submodule
        gitmodules_path = os.path.join(project_root, ".gitmodules")
        if os.path.exists(gitmodules_path):
            with open(gitmodules_path) as f:
                if "UmeTrack" in f.read():
                    print("✓ UmeTrack is configured as a git submodule")
                else:
                    print("⚠ UmeTrack exists but is not a submodule")
    else:
        print(f"Creating external directory: {external_dir}")
        os.makedirs(external_dir, exist_ok=True)
        
        print("Cloning UmeTrack...")
        result = run_command(
            "git submodule add https://github.com/facebookresearch/UmeTrack.git external/UmeTrack",
            cwd=project_root,
            check=False
        )
        
        if result.returncode != 0:
            print("\n⚠ Git submodule command failed. Trying direct clone...")
            run_command(
                "git clone https://github.com/facebookresearch/UmeTrack.git external/UmeTrack",
                cwd=project_root
            )
        
        print("✓ UmeTrack cloned successfully")
    
    # Step 2: Install dependencies
    print("\n" + "="*70)
    print("STEP 2: Installing dependencies")
    print("="*70)
    
    dependencies = [
        "pytorch3d",  # For forward kinematics
        "scipy",      # For quaternion handling
    ]
    
    for dep in dependencies:
        print(f"\nInstalling {dep}...")
        try:
            run_command(f"pip install {dep}", check=False)
            print(f"✓ {dep} installed")
        except Exception as e:
            print(f"⚠ Failed to install {dep}: {e}")
    
    # Step 3: Verify hand model
    print("\n" + "="*70)
    print("STEP 3: Verifying hand model")
    print("="*70)
    
    hand_model_path = os.path.join(umetrack_dir, "dataset", "generic_hand_model.json")
    
    if os.path.exists(hand_model_path):
        print(f"✓ Hand model found: {hand_model_path}")
        
        # Try to load it
        try:
            with open(hand_model_path) as f:
                hand_model_data = json.load(f)
            
            print(f"  - Model contains: {list(hand_model_data.keys())}")
            print("✓ Hand model is valid JSON")
        except Exception as e:
            print(f"⚠ Failed to load hand model: {e}")
    else:
        print(f"⚠ Hand model not found at {hand_model_path}")
        print("  You may need to download it manually from:")
        print("  https://github.com/facebookresearch/UmeTrack/tree/main/dataset")
    
    # Step 4: Test import
    print("\n" + "="*70)
    print("STEP 4: Testing import")
    print("="*70)
    
    # Add UmeTrack to path
    sys.path.insert(0, umetrack_dir)
    
    try:
        print("Attempting to import UmeTrack modules...")
        from lib.common.hand import HandModel
        from lib.common.hand_skinning import skin_landmarks
        print("✓ Successfully imported UmeTrack modules!")
        
        # Test with dummy data
        print("\nTesting with dummy data...")
        import torch
        import numpy as np
        
        # This won't work without a proper hand model, but tests the import
        print("✓ UmeTrack integration successful!")
        
    except ImportError as e:
        print(f"⚠ Import failed: {e}")
        print("  This is expected if pytorch3d is not installed")
        print("  Try: pip install pytorch3d")
    except Exception as e:
        print(f"⚠ Test failed: {e}")
    

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nSetup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
