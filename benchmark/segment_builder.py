"""
Segment Builder

Groups extracted frames into segments (batches) for benchmarking.

A segment is a collection of frames that will be processed together by the VLM.
This module scans the frames directory and creates segments for benchmarking.

Usage:
    from segment_builder import build_segments_from_folder
    
    segments = build_segments_from_folder(
        frames_folder="./frames",
        segment_size=8,
        overlap=0
    )
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class SegmentInfo:
    """Information about a single segment."""
    
    def __init__(self, segment_id: str, frame_paths: List[Path], video_name: str):
        """
        Initialize a segment.
        
        Args:
            segment_id: Unique identifier for this segment
            frame_paths: List of frame file paths in this segment
            video_name: Name of the video this segment came from
        """
        self.segment_id = segment_id
        self.frame_paths = frame_paths
        self.video_name = video_name
        self.num_frames = len(frame_paths)
    
    def __repr__(self):
        return f"Segment(id={self.segment_id}, frames={self.num_frames}, video={self.video_name})"
    
    def to_dict(self) -> dict:
        """Convert segment info to dictionary."""
        return {
            "segment_id": self.segment_id,
            "video_name": self.video_name,
            "num_frames": self.num_frames,
            "frame_paths": [str(p) for p in self.frame_paths],
        }


def build_segments(
    frame_paths: List[Path],
    segment_size: int,
    overlap: int = 0,
) -> List[List[Path]]:
    """
    Group frame paths into segments with optional overlap.
    
    Args:
        frame_paths: List of frame file paths (must be sorted)
        segment_size: Number of frames per segment
        overlap: Number of overlapping frames between segments
        
    Returns:
        List of segments, where each segment is a list of frame paths
    """
    if not frame_paths:
        return []
    
    if segment_size <= 0:
        raise ValueError(f"segment_size must be positive, got {segment_size}")
    
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    
    if overlap >= segment_size:
        raise ValueError(f"overlap ({overlap}) must be less than segment_size ({segment_size})")
    
    segments = []
    stride = segment_size - overlap
    
    for i in range(0, len(frame_paths), stride):
        segment = frame_paths[i : i + segment_size]
        
        # Only include segments that have at least segment_size frames (except last one)
        if len(segment) > 0:
            segments.append(segment)
    
    return segments


def build_segments_from_folder(
    frames_folder: Path,
    segment_size: int = 8,
    overlap: int = 0,
) -> Tuple[List[SegmentInfo], Dict[str, int]]:
    """
    Build segments from all frames in a folder.
    
    Scans the frames folder, finds all videos, extracts frames,
    and groups them into segments.
    
    Args:
        frames_folder: Path to folder containing frame subfolders
        segment_size: Number of frames per segment
        overlap: Number of overlapping frames between segments
        
    Returns:
        Tuple of (list of SegmentInfo, statistics dict)
    """
    frames_folder = Path(frames_folder)
    
    if not frames_folder.exists():
        raise FileNotFoundError(f"Frames folder not found: {frames_folder}")
    
    logger.info(f"Building segments from {frames_folder}")
    logger.info(f"Segment size: {segment_size}, Overlap: {overlap}")
    
    all_segments = []
    stats = {
        "total_videos": 0,
        "total_segments": 0,
        "total_frames": 0,
        "videos": {},
    }
    
    # Find all video folders
    video_folders = sorted([
        d for d in frames_folder.iterdir()
        if d.is_dir()
    ])
    
    logger.info(f"Found {len(video_folders)} video folders")
    
    segment_counter = 0
    
    for video_folder in video_folders:
        video_name = video_folder.name
        
        # Find all frame files
        frame_files = sorted([
            f for f in video_folder.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        
        if not frame_files:
            logger.warning(f"No frames found in {video_name}")
            continue
        
        logger.info(f"  {video_name}: {len(frame_files)} frames")
        
        # Build segments for this video
        segments = build_segments(frame_files, segment_size, overlap)
        
        for segment_idx, segment_frames in enumerate(segments):
            segment_id = f"{video_name}_seg_{segment_idx + 1:04d}"
            segment_info = SegmentInfo(
                segment_id=segment_id,
                frame_paths=segment_frames,
                video_name=video_name,
            )
            all_segments.append(segment_info)
            segment_counter += 1
        
        # Update statistics
        stats["total_videos"] += 1
        stats["total_frames"] += len(frame_files)
        stats["total_segments"] += len(segments)
        stats["videos"][video_name] = {
            "frames": len(frame_files),
            "segments": len(segments),
        }
    
    logger.info("=" * 60)
    logger.info("Segment Building Summary:")
    logger.info(f"  Total videos: {stats['total_videos']}")
    logger.info(f"  Total frames: {stats['total_frames']}")
    logger.info(f"  Total segments: {stats['total_segments']}")
    
    for video_name, video_stats in stats["videos"].items():
        logger.info(
            f"    {video_name}: "
            f"{video_stats['frames']} frames → {video_stats['segments']} segments"
        )
    
    return all_segments, stats


def get_segment_info_string(segments: List[SegmentInfo]) -> str:
    """
    Generate a human-readable summary of segments.
    
    Args:
        segments: List of SegmentInfo objects
        
    Returns:
        Formatted string with segment breakdown
    """
    if not segments:
        return "No segments found"
    
    total_frames = sum(seg.num_frames for seg in segments)
    num_segments = len(segments)
    
    info = f"Total segments: {num_segments}\n"
    info += f"Total frames: {total_frames}\n"
    
    if segments:
        sizes = [seg.num_frames for seg in segments]
        avg_size = total_frames / num_segments
        max_size = max(sizes)
        min_size = min(sizes)
        info += f"Average frames per segment: {avg_size:.1f}\n"
        info += f"Max frames per segment: {max_size}\n"
        info += f"Min frames per segment: {min_size}\n"
    
    return info


def validate_segments(segments: List[SegmentInfo]) -> bool:
    """
    Validate that all segment frames exist.
    
    Args:
        segments: List of SegmentInfo objects
        
    Returns:
        True if all frames exist, False otherwise
    """
    valid = True
    
    for segment in segments:
        for frame_path in segment.frame_paths:
            if not frame_path.exists():
                logger.warning(f"Frame not found: {frame_path}")
                valid = False
    
    return valid

