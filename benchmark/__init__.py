"""
Qwen VLM Segment-Based Benchmarking System.

A comprehensive benchmarking suite for Vision Language Models on Intel NUC.
"""

__version__ = "1.0.0"
__author__ = "Video Analysis Team"

from .benchmark_metrics import BenchmarkMetrics, create_metrics
from .segment_builder import build_segments
from .vlm_processor_segment import SegmentVLMProcessor

__all__ = [
    "BenchmarkMetrics",
    "create_metrics",
    "build_segments",
    "SegmentVLMProcessor",
]
