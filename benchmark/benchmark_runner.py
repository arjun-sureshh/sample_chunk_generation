"""
Benchmark Runner - Main Orchestrator

Orchestrates the complete VLM benchmarking workflow:
1. Loads configuration
2. Loads/verifies extracted frames
3. Builds segments
4. Iterates through model/quantization/batch combinations
5. Runs inference
6. Collects metrics
7. Saves results to CSV

Usage:
    python benchmark_runner.py
"""

import argparse
import csv
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

import torch

from frame_extractor import extract_all_videos
from pipeline_config import (
    ANALYSIS_PROMPT,
    BATCH_SIZES,
    FRAME_EXTRACTION,
    FRAMES_OUTPUT_FOLDER,
    INFERENCE_CONFIG,
    LOGGING,
    MODELS,
    OUTPUT_CONFIG,
    QUANTIZATION_MODES,
    RESULTS_FOLDER,
    SEGMENT_CONFIG,
    VIDEO_FOLDER,
)
from segment_builder import build_segments_from_folder, validate_segments
from vlm_processor_segment import SegmentVLMProcessor

logger = logging.getLogger(__name__)


def setup_logging(level=logging.INFO):
    """Configure logging."""
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
    )


def ensure_frames_extracted(
    video_folder: Path,
    frames_folder: Path,
    frames_per_second: float,
):
    """
    Ensure frames are extracted. Extract if not present.
    
    Args:
        video_folder: Path to videos
        frames_folder: Path to save frames
        frames_per_second: Sampling rate
    """
    frames_folder = Path(frames_folder)
    
    # Check if frames already exist
    if frames_folder.exists() and list(frames_folder.iterdir()):
        logger.info(f"Frames already exist at {frames_folder}")
        frame_count = sum(
            len(list(d.glob("*.jpg")))
            for d in frames_folder.iterdir()
            if d.is_dir()
        )
        logger.info(f"Found {frame_count} existing frames")
        return
    
    logger.info("Extracting frames from videos...")
    extract_all_videos(
        video_folder=video_folder,
        output_folder=frames_folder,
        frames_per_second=frames_per_second,
    )


def initialize_results_csv(csv_path: Path):
    """Initialize results CSV with header."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "model_name",
                "quantization",
                "batch_size",
                "num_frames",
                "ttft_seconds",
                "tokens_per_second",
                "total_latency_seconds",
                "tokens_generated",
                "memory_used_mb",
                "peak_memory_mb",
            ])
        logger.info(f"Created results CSV: {csv_path}")


def append_results_csv(csv_path: Path, row: dict):
    """Append a row to results CSV."""
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


def repeat_frames_to_batch_size(frame_paths: List[Path], batch_size: int) -> List[Path]:
    """
    Repeat frame paths to reach desired batch size.
    
    Args:
        frame_paths: Available frames
        batch_size: Desired batch size
        
    Returns:
        Frame paths repeated as needed
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive")
    
    if len(frame_paths) >= batch_size:
        return frame_paths[:batch_size]
    
    repeated = frame_paths.copy()
    while len(repeated) < batch_size:
        repeated.extend(frame_paths)
    
    return repeated[:batch_size]


def run_benchmark():
    """Main benchmark execution."""
    print("\n" + "=" * 70)
    print("VLM SEGMENT-BASED BENCHMARK PIPELINE")
    print("=" * 70 + "\n")
    
    # Setup logging
    log_level = getattr(logging, LOGGING.get("level", "INFO"))
    setup_logging(level=log_level)
    
    # Create output directory
    results_folder = Path(RESULTS_FOLDER)
    results_folder.mkdir(parents=True, exist_ok=True)
    
    # Ensure frames are extracted
    logger.info("Step 1: Verify frames")
    logger.info("-" * 70)
    
    frames_folder = Path(FRAMES_OUTPUT_FOLDER)
    video_folder = Path(VIDEO_FOLDER)
    
    if not video_folder.exists():
        logger.error(f"Video folder not found: {video_folder}")
        logger.error("Create a 'videos/' folder and add video files")
        return 1
    
    ensure_frames_extracted(
        video_folder=video_folder,
        frames_folder=frames_folder,
        frames_per_second=FRAME_EXTRACTION.get("frames_per_second", 0.5),
    )
    
    # Build segments from extracted frames
    logger.info("\nStep 2: Build segments")
    logger.info("-" * 70)
    
    try:
        segments, segment_stats = build_segments_from_folder(
            frames_folder=frames_folder,
            segment_size=SEGMENT_CONFIG.get("segment_size", 8),
            overlap=SEGMENT_CONFIG.get("overlap", 0),
        )
    except Exception as e:
        logger.error(f"Failed to build segments: {e}")
        return 1
    
    if not segments:
        logger.error("No segments built!")
        return 1
    
    if not validate_segments(segments):
        logger.warning("Some frames missing!")
    
    logger.info(f"\nBuilt {len(segments)} segments from {segment_stats['total_videos']} videos")
    
    # Initialize results CSV
    logger.info("\nStep 3: Initialize results storage")
    logger.info("-" * 70)
    
    csv_path = Path(OUTPUT_CONFIG.get("results_csv", "benchmark_results/results.csv"))
    initialize_results_csv(csv_path)
    
    # Run benchmarks
    logger.info("\nStep 4: Run benchmarks")
    logger.info("-" * 70)
    
    total_tests = len(MODELS) * len(QUANTIZATION_MODES) * len(BATCH_SIZES)
    test_count = 0
    successful_tests = 0
    failed_tests = 0
    
    for model_config in MODELS:
        model_name = model_config["name"]
        
        for quantization in QUANTIZATION_MODES:
            logger.info(f"\nLoading model: {model_name}")
            logger.info(f"Quantization: {quantization}")
            
            try:
                processor = SegmentVLMProcessor(
                    model_name=model_name,
                    quantization=quantization,
                    max_tokens=INFERENCE_CONFIG.get("max_new_tokens", 200),
                )
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
                continue
            
            for batch_size in BATCH_SIZES:
                test_count += 1
                
                # Use first segment for benchmarking
                segment = segments[0]
                
                # Adjust frames to match batch_size
                batch_frames = repeat_frames_to_batch_size(
                    segment.frame_paths,
                    batch_size,
                )
                
                logger.info(
                    f"[{test_count}/{total_tests}] {model_name.split('/')[-1]} | "
                    f"{quantization} | batch={batch_size}"
                )
                
                try:
                    # Run inference
                    start_time = time.perf_counter()
                    
                    result = processor.process_segment(
                        frame_paths=batch_frames,
                        prompt=ANALYSIS_PROMPT,
                    )
                    
                    end_time = time.perf_counter()
                    
                    # Log metrics
                    logger.info(f"  TTFT: {result['ttft_seconds']:.4f}s")
                    logger.info(f"  Throughput: {result['tokens_per_second']:.2f} tokens/sec")
                    logger.info(f"  Total latency: {result['total_latency_seconds']:.4f}s")
                    logger.info(f"  Tokens: {result['tokens_generated']}")
                    
                    if result.get('memory_used_mb'):
                        logger.info(f"  Memory: {result['memory_used_mb']:.1f} MB")
                    
                    # Append to CSV
                    row = {
                        "timestamp": datetime.now().isoformat(),
                        "model_name": model_name,
                        "quantization": quantization,
                        "batch_size": batch_size,
                        "num_frames": len(batch_frames),
                        "ttft_seconds": f"{result['ttft_seconds']:.6f}",
                        "tokens_per_second": f"{result['tokens_per_second']:.4f}",
                        "total_latency_seconds": f"{result['total_latency_seconds']:.6f}",
                        "tokens_generated": result["tokens_generated"],
                        "memory_used_mb": f"{result.get('memory_used_mb', ''):.1f}" if result.get('memory_used_mb') else "",
                        "peak_memory_mb": f"{result.get('peak_memory_mb', ''):.1f}" if result.get('peak_memory_mb') else "",
                    }
                    append_results_csv(csv_path, row)
                    successful_tests += 1
                    
                except Exception as e:
                    logger.error(f"  Error: {e}")
                    failed_tests += 1
            
            # Cleanup
            processor.cleanup()
            torch.cuda.empty_cache()
    
    # Print summary
    logger.info("\n" + "=" * 70)
    logger.info("BENCHMARK COMPLETE")
    logger.info("=" * 70)
    logger.info(f"\nResults:")
    logger.info(f"  Total tests: {test_count}")
    logger.info(f"  Successful: {successful_tests}")
    logger.info(f"  Failed: {failed_tests}")
    logger.info(f"\nResults saved to: {csv_path}")
    logger.info("\nNext step: Generate report with:")
    logger.info("  python benchmark/report_generator.py\n")
    
    return 0 if failed_tests == 0 else 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run VLM benchmarking pipeline"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    try:
        return run_benchmark()
    except KeyboardInterrupt:
        logger.info("\n\nBenchmark interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"\nFatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
