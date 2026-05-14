#!/usr/bin/env python
"""
Quick setup script for the VLM benchmarking system.

Usage:
    python setup_benchmark.py
"""

import sys
from pathlib import Path
import shutil


def main():
    """Set up benchmark system."""
    print("\n" + "="*60)
    print("VLM BENCHMARK SETUP")
    print("="*60 + "\n")
    
    benchmark_dir = Path(__file__).parent / "benchmark"
    test_images_dir = benchmark_dir / "test_images"
    
    # Check if directories exist
    if not benchmark_dir.exists():
        print("[ERROR] benchmark directory not found!")
        return False
    
    print(f"✓ Benchmark directory found: {benchmark_dir}")
    
    # Check config
    config_path = benchmark_dir / "config.yaml"
    if not config_path.exists():
        print("[ERROR] config.yaml not found!")
        return False
    
    print(f"✓ Configuration file found: {config_path}")
    
    # Check Python modules
    required_modules = [
        "torch",
        "transformers",
        "PIL",
        "yaml",
        "matplotlib",
    ]
    
    print("\nChecking dependencies...")
    missing = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ✗ {module} (missing)")
            missing.append(module)
    
    if missing:
        print(f"\n[WARNING] Missing packages: {', '.join(missing)}")
        print("Run: pip install -r Backend/requirements.txt")
        return False
    
    print("\n✓ All required packages installed")
    
    # Check test images
    print(f"\nTest images directory: {test_images_dir}")
    
    if not test_images_dir.exists():
        print("  Creating test_images directory...")
        test_images_dir.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created: {test_images_dir}")
    
    image_count = len(list(test_images_dir.glob("*.[jp][pn]g")))
    if image_count == 0:
        print("  [WARNING] No test images found!")
        print(f"  Add image files to: {test_images_dir}")
    else:
        print(f"  ✓ Found {image_count} test images")
    
    # Print quick start instructions
    print("\n" + "="*60)
    print("QUICK START")
    print("="*60 + "\n")
    
    print("1. Add test images:")
    print(f"   cp /path/to/images/*.jpg {test_images_dir}/\n")
    
    print("2. Run benchmark:")
    print("   python -m benchmark.benchmark_runner\n")
    
    print("3. Generate report:")
    print("   python -m benchmark.report_generator\n")
    
    print("="*60 + "\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
