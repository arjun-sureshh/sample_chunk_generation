"""
Frame Extractor

Extracts frames from all videos in a folder and saves them organized by video name.

Usage:
    python frame_extractor.py --video_folder ./videos --output_folder ./frames --fps 0.5
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def setup_logging(level=logging.INFO):
    """Configure logging."""
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
    )


def extract_frames(
    video_path: Path,
    output_folder: Path,
    frames_per_second: float = 0.5,
    max_frames: int = None,
) -> int:
    """
    Extract frames from a single video file.
    
    Args:
        video_path: Path to video file
        output_folder: Folder to save frames (organized by video name)
        frames_per_second: Sampling rate (0.5 = 1 frame every 2 seconds)
        max_frames: Maximum frames to extract (None = all)
        
    Returns:
        Number of frames extracted
    """
    video_name = video_path.stem  # filename without extension
    output_dir = output_folder / video_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Processing: {video_path.name}")
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"  FPS: {fps}")
    logger.info(f"  Total frames: {total_frames}")
    
    # Calculate sampling interval
    if fps > 0:
        interval = max(int(fps / frames_per_second), 1)
    else:
        interval = 1
    
    logger.info(f"  Sampling interval: {interval} frames ({frames_per_second} fps)")
    
    extracted_count = 0
    frame_index = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Sample frames at specified interval
        if frame_index % interval == 0:
            if max_frames and extracted_count >= max_frames:
                break
            
            frame_filename = output_dir / f"frame_{extracted_count + 1:05d}.jpg"
            success = cv2.imwrite(str(frame_filename), frame)
            
            if success:
                extracted_count += 1
                if extracted_count % 50 == 0:
                    logger.info(f"  Extracted {extracted_count} frames...")
        
        frame_index += 1
    
    cap.release()
    
    logger.info(f"  Completed: Extracted {extracted_count} frames to {output_dir}")
    
    return extracted_count


def extract_all_videos(
    video_folder: Path,
    output_folder: Path,
    frames_per_second: float = 0.5,
    max_frames: int = None,
) -> dict:
    """
    Extract frames from all videos in a folder.
    
    Args:
        video_folder: Folder containing video files
        output_folder: Folder to save extracted frames
        frames_per_second: Sampling rate
        max_frames: Max frames per video
        
    Returns:
        Dictionary with extraction statistics
    """
    video_folder = Path(video_folder)
    output_folder = Path(output_folder)
    
    if not video_folder.exists():
        logger.error(f"Video folder not found: {video_folder}")
        raise FileNotFoundError(f"Video folder not found: {video_folder}")
    
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Find all video files
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv"}
    video_files = [
        f for f in video_folder.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ]
    
    if not video_files:
        logger.error(f"No video files found in {video_folder}")
        raise FileNotFoundError(f"No video files found in {video_folder}")
    
    logger.info(f"Found {len(video_files)} video files")
    logger.info("=" * 60)
    
    stats = {
        "total_videos": len(video_files),
        "videos_processed": 0,
        "total_frames_extracted": 0,
        "videos": {},
    }
    
    for video_path in sorted(video_files):
        try:
            frames_count = extract_frames(
                video_path,
                output_folder,
                frames_per_second=frames_per_second,
                max_frames=max_frames,
            )
            
            stats["videos_processed"] += 1
            stats["total_frames_extracted"] += frames_count
            stats["videos"][video_path.name] = frames_count
            
        except Exception as e:
            logger.error(f"Error processing {video_path.name}: {e}")
    
    logger.info("=" * 60)
    logger.info("Frame Extraction Summary:")
    logger.info(f"  Total videos: {stats['total_videos']}")
    logger.info(f"  Processed: {stats['videos_processed']}")
    logger.info(f"  Total frames extracted: {stats['total_frames_extracted']}")
    
    for video_name, frame_count in stats["videos"].items():
        logger.info(f"    {video_name}: {frame_count} frames")
    
    return stats


def main():
    """Main entry point for frame extraction."""
    # Default paths resolved relative to this file so that
    # `python -m benchmark.frame_extractor` works from any CWD.
    _here = Path(__file__).parent
    _default_videos = str(_here / "videos")
    _default_frames = str(_here / "frames")

    parser = argparse.ArgumentParser(
        description="Extract frames from videos in a folder"
    )
    parser.add_argument(
        "--video_folder",
        type=str,
        default=_default_videos,
        help=f"Folder containing video files (default: {_default_videos})",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=_default_frames,
        help=f"Output folder for extracted frames (default: {_default_frames})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.5,
        help="Frames per second to extract (default: 0.5)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Maximum frames per video (default: None = all)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(level=log_level)
    
    logger.info("VLM Benchmark Pipeline - Frame Extractor")
    logger.info("=" * 60)
    
    try:
        stats = extract_all_videos(
            video_folder=args.video_folder,
            output_folder=args.output_folder,
            frames_per_second=args.fps,
            max_frames=args.max_frames,
        )
        
        logger.info("\n✓ Frame extraction complete!")
        return 0
        
    except Exception as e:
        logger.error(f"\n✗ Frame extraction failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
