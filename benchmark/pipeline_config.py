"""
VLM Benchmark Pipeline Configuration

Defines all parameters for the end-to-end benchmarking workflow:
- Video folder paths
- Frame extraction settings
- Model configurations
- Quantization modes
- Batch sizes
- Output paths
"""

# Video and Frame Paths
VIDEO_FOLDER = "./videos"
FRAMES_OUTPUT_FOLDER = "./frames"
RESULTS_FOLDER = "./benchmark_results"

# Frame Extraction Configuration
FRAME_EXTRACTION = {
    "frames_per_second": 0.5,  # Extract 1 frame every 2 seconds (0.5 fps)
    "max_frames_per_video": None,  # None = extract all, or set to integer limit
    "image_format": "jpg",
}

# Segment Configuration
SEGMENT_CONFIG = {
    "segment_size": 8,  # Number of frames per segment
    "overlap": 0,  # Number of overlapping frames between segments
}

# VLM Models to Benchmark
MODELS = [
    {
        "name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "provider": "huggingface",
    },
    {
        "name": "Qwen/Qwen3-VL-7B-Instruct",
        "provider": "huggingface",
    },
    # {
    #     "name": "Qwen/Qwen-VL-4B",
    #     "provider": "huggingface",
    # },
]

# Quantization Modes to Test
QUANTIZATION_MODES = [
    "fp16",   # Half precision
    "int8",   # 8-bit integer
    "4bit",   # 4-bit integer
]

# Batch Sizes to Test
BATCH_SIZES = [1, 4, 8]

# Model Inference Configuration
INFERENCE_CONFIG = {
    "max_new_tokens": 200,
    "temperature": 0.0,
    "do_sample": False,
    "device": "cuda",  # or "cpu"
}

# Prompt for VLM Analysis
ANALYSIS_PROMPT = """Analyze these retail store frames. Summarize:
- Customer activities and behavior
- Staff members and their locations
- Notable products or displays
- Overall store atmosphere and activity level

Provide a concise summary focused on retail operations and customer interactions."""

# Output Configuration
OUTPUT_CONFIG = {
    "results_csv": "benchmark_results/results.csv",
    "report_markdown": "benchmark_results/benchmark_report.md",
    "chart_ttft": "benchmark_results/chart_ttft.png",
    "chart_throughput": "benchmark_results/chart_throughput.png",
    "chart_memory": "benchmark_results/chart_memory.png",
}

# Logging
LOGGING = {
    "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "format": "[%(levelname)s] %(message)s",
}
