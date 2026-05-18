"""
Central configuration for the VLM benchmarking pipeline.

Edit this file to change which models, quantizations, and batch sizes are tested.
No other file needs to be modified.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# Paths  (all resolved relative to this file)
# ─────────────────────────────────────────────
_BASE = Path(__file__).parent

VIDEO_FOLDER        = _BASE / "videos"
FRAMES_FOLDER       = _BASE / "frames"
RESULTS_FOLDER      = _BASE.parent / "benchmark_results"

# ─────────────────────────────────────────────
# Models to benchmark
# ─────────────────────────────────────────────
MODELS = [
    "Qwen/Qwen2-VL-2B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-2B-Instruct",
    
]

# ─────────────────────────────────────────────
# Quantization modes
#   fp16  → torch.float16  (~12 GB VRAM on 7B)
#   int8  → bitsandbytes 8-bit  (~8 GB VRAM)
#   4bit  → bitsandbytes 4-bit  (~4 GB VRAM)
# ─────────────────────────────────────────────
QUANTIZATIONS = [
    "fp16",
    "int8",
    "4bit",
]

# ─────────────────────────────────────────────
# Batch sizes  (frames processed per run)
# ─────────────────────────────────────────────
BATCH_SIZES = [1, 4, 8]

# ─────────────────────────────────────────────
# Frame extraction settings (used when frames
# are missing and need to be generated)
# ─────────────────────────────────────────────
FRAME_EXTRACTION = {
    "frames_per_second": 0.5,   # 1 frame every 2 s
    "max_frames": None,          # None = extract all
}

# ─────────────────────────────────────────────
# Inference settings
# ─────────────────────────────────────────────
MAX_NEW_TOKENS = 150

ANALYSIS_PROMPT = (
    "Analyze this retail store image. Describe: "
    "customer activities, staff members, visible products, "
    "and the overall atmosphere of the store."
)
