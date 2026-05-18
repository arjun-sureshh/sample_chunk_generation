"""
VLM Benchmarking package.

Exposes the main public API; heavy model-loading classes are imported
lazily inside the sub-modules so that importing the package itself
(e.g. when running python -m benchmark.frame_extractor) is fast and
never triggers a model download.
"""

__version__ = "1.0.0"

# Lightweight helpers — always safe to import
from .benchmark_metrics import BenchmarkMetrics, create_metrics
from .segment_builder import SegmentInfo, build_segments, build_segments_from_folder

__all__ = [
    "BenchmarkMetrics",
    "create_metrics",
    "SegmentInfo",
    "build_segments",
    "build_segments_from_folder",
]
