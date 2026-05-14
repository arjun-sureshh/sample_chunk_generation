"""
BENCHMARK PIPELINE - Complete Architecture Overview

This document provides a comprehensive overview of the VLM benchmarking pipeline.
"""

# ============================================================
# ARCHITECTURE DIAGRAM
# ============================================================

"""
INPUT:
videos/
   ├── video1.mp4
   ├── video2.mp4
   └── video3.mp4

PIPELINE:

   [1] FRAME EXTRACTION (Run Once)
   ┌─────────────────────────────────────────┐
   │ frame_extractor.py                      │
   │ - Load each video                       │
   │ - Sample frames at configurable fps     │
   │ - Save frames organized by video        │
   │                                         │
   │ Output: frames/<video_name>/*.jpg       │
   └─────────────────────────────────────────┘
            ↓
   frames/
   ├── video1/
   │   ├── frame_00001.jpg
   │   ├── frame_00002.jpg
   │   └── ...
   ├── video2/
   │   ├── frame_00001.jpg
   │   └── ...
   └── video3/
            ↓

   [2] SEGMENT BUILDING
   ┌─────────────────────────────────────────┐
   │ segment_builder.py                      │
   │ - Scan frames folder                    │
   │ - Build SegmentInfo objects             │
   │ - Group frames into segments            │
   │                                         │
   │ Output: List<SegmentInfo>               │
   │   segment_id: "video1_seg_0001"         │
   │   frame_paths: [path1, path2, ...]      │
   │   video_name: "video1"                  │
   │   num_frames: 8                         │
   └─────────────────────────────────────────┘
            ↓

   [3] BENCHMARK EXECUTION
   ┌─────────────────────────────────────────┐
   │ benchmark_runner.py                     │
   │ - Load configuration from               │
   │   pipeline_config.py                    │
   │ - For each model:                       │
   │   - Load model (vlm_processor_segment)  │
   │   - For each quantization:              │
   │     - For each batch_size:              │
   │       - Run inference                   │
   │       - Measure metrics                 │
   │       - Save to CSV                     │
   │                                         │
   │ Output: benchmark_results/results.csv   │
   └─────────────────────────────────────────┘
            ↓
   benchmark_results/
   ├── results.csv
            ↓

   [4] REPORT GENERATION
   ┌─────────────────────────────────────────┐
   │ report_generator.py                     │
   │ - Load results.csv                      │
   │ - Create comparison tables              │
   │ - Generate charts                       │
   │ - Write markdown report                 │
   │                                         │
   │ Outputs:                                │
   │ - benchmark_report.md (tables)          │
   │ - chart_ttft.png (TTFT comparison)      │
   │ - chart_throughput.png (throughput)     │
   └─────────────────────────────────────────┘
            ↓
   benchmark_results/
   ├── results.csv
   ├── benchmark_report.md
   ├── chart_ttft.png
   └── chart_throughput.png

OUTPUT:
benchmark_report.md (markdown with tables and findings)
chart_ttft.png (visual comparison)
chart_throughput.png (visual comparison)
"""


# ============================================================
# DETAILED COMPONENT DESCRIPTION
# ============================================================

"""
1. FRAME EXTRACTOR (frame_extractor.py)
   ─────────────────────────────────────
   
   Purpose: Extract frames from all videos in a folder (one-time operation)
   
   Configuration:
   - frames_per_second: Sampling rate (0.5 = 1 frame every 2 seconds)
   - max_frames_per_video: Limit frames per video (None = all)
   - image_format: Output format (jpg, png, etc.)
   
   Input: videos/ folder with MP4/AVI/MKV files
   Output: frames/<video_name>/frame_XXXXX.jpg
   
   Functions:
   - extract_frames(video_path, output_folder, fps, max_frames)
   - extract_all_videos(video_folder, output_folder, fps, max_frames)
   
   Usage:
   python frame_extractor.py \\
     --video_folder ./videos \\
     --output_folder ./frames \\
     --fps 0.5 \\
     --max_frames None


2. SEGMENT BUILDER (segment_builder.py)
   ────────────────────────────────────
   
   Purpose: Organize extracted frames into segments for batch processing
   
   Configuration:
   - segment_size: Number of frames per segment (8)
   - overlap: Overlapping frames between segments (0)
   
   Classes:
   - SegmentInfo: Represents a segment with frame paths and metadata
   
   Functions:
   - build_segments(frame_paths, segment_size, overlap)
   - build_segments_from_folder(frames_folder, segment_size, overlap)
   - validate_segments(segments)
   - get_segment_info_string(segments)
   
   Output:
   - List of SegmentInfo objects
   - Each contains: segment_id, frame_paths, video_name, num_frames


3. VLM PROCESSOR (vlm_processor_segment.py)
   ────────────────────────────────────────
   
   Purpose: Load and run VLM inference on frame segments
   
   Configuration:
   - model_name: HuggingFace model ID
   - quantization: fp16, int8, or 4bit
   - max_tokens: Maximum tokens to generate
   - device: cuda or cpu
   
   Class:
   - SegmentVLMProcessor: Loads model with quantization, runs inference
   
   Methods:
   - __init__(model_name, quantization, device, max_tokens)
   - _load_model(): Load model with quantization settings
   - process_segment(frame_paths, prompt): Run inference on frames
   - cleanup(): Clean up memory
   
   Returns:
   {
       "generated_text": "...",
       "tokens_generated": 87,
       "ttft_seconds": 0.5432,
       "generation_time": 1.923,
       "total_latency_seconds": 2.1234,
       "memory_used_mb": 12543.2,
       "peak_memory_mb": 13245.6
   }


4. BENCHMARK RUNNER (benchmark_runner.py)
   ──────────────────────────────────────
   
   Purpose: Orchestrate complete benchmarking workflow
   
   Workflow:
   1. Verify frames are extracted (auto-extract if needed)
   2. Build segments from frames
   3. Initialize results CSV
   4. For each model:
      - Load model
      - For each quantization:
         - For each batch_size:
            - Run inference
            - Collect metrics
            - Save to CSV
      - Cleanup model
   5. Print summary
   
   Configuration: Uses pipeline_config.py
   - MODELS: List of Qwen models to test
   - QUANTIZATION_MODES: fp16, int8, 4bit
   - BATCH_SIZES: 1, 4, 8, etc.
   - ANALYSIS_PROMPT: Custom prompt for VLM
   
   Input: Extracted frames in frames/ folder
   Output: benchmark_results/results.csv
   
   Usage:
   python -m benchmark.benchmark_runner


5. BENCHMARK METRICS (benchmark_metrics.py)
   ───────────────────────────────────────
   
   Purpose: Define and calculate performance metrics
   
   Class:
   - BenchmarkMetrics: Data class for storing metrics
   
   Functions:
   - calculate_ttft(start_time, first_token_time)
   - calculate_tokens_per_second(total_tokens, generation_time)
   - calculate_total_latency(start_time, end_time)
   - get_memory_usage(): GPU/CPU memory
   - create_metrics(...): Build BenchmarkMetrics object
   
   Metrics Calculated:
   - TTFT: Time to first token
   - Tokens/sec: Generation speed
   - Total latency: End-to-end time
   - Memory usage: GPU/CPU consumption


6. REPORT GENERATOR (report_generator.py)
   ──────────────────────────────────────
   
   Purpose: Generate markdown report and charts from results.csv
   
   Functions:
   - load_results_csv(csv_path): Read results
   - create_model_comparison_table(): Single-image comparison
   - create_batch_size_table(): Batch impact
   - create_quantization_table(): Quantization impact
   - generate_ttft_chart(): Visual TTFT comparison
   - generate_throughput_chart(): Visual throughput comparison
   - summarize_findings(): Key findings summary
   - generate_report(): Main orchestrator
   
   Outputs:
   - benchmark_report.md: Markdown with tables
   - chart_ttft.png: TTFT comparison chart
   - chart_throughput.png: Throughput comparison chart
   
   Usage:
   python -m benchmark.report_generator \\
     --results benchmark_results/results.csv \\
     --output benchmark_results/benchmark_report.md


7. PIPELINE CONFIG (pipeline_config.py)
   ────────────────────────────────────
   
   Purpose: Centralized configuration for entire pipeline
   
   Configuration Options:
   
   VIDEO_FOLDER: Source videos (default: ./videos)
   FRAMES_OUTPUT_FOLDER: Where to save frames (default: ./frames)
   RESULTS_FOLDER: Output folder (default: ./benchmark_results)
   
   FRAME_EXTRACTION:
   - frames_per_second: Sampling rate
   - max_frames_per_video: Limit per video
   - image_format: Output format
   
   SEGMENT_CONFIG:
   - segment_size: Frames per segment
   - overlap: Overlapping frames
   
   MODELS: List of models to test
   QUANTIZATION_MODES: [fp16, int8, 4bit]
   BATCH_SIZES: [1, 4, 8, ...]
   
   INFERENCE_CONFIG:
   - max_new_tokens: Output length
   - temperature: 0.0 (deterministic)
   - do_sample: False (greedy)
   - device: cuda or cpu
   
   ANALYSIS_PROMPT: Custom prompt for VLM
   
   OUTPUT_CONFIG: Paths for results files
"""


# ============================================================
# DATA FLOW & EXAMPLES
# ============================================================

"""
STEP 1: Frame Extraction
─────────────────────

Input:
  videos/movie1.mp4 (10 minutes, 30 fps)

Process:
  - FPS: 0.5 (1 frame every 2 seconds)
  - Total frames in video: 10*60*30 = 18,000
  - Frames to extract: 10*60*0.5 = 300

Output:
  frames/
    movie1/
      frame_00001.jpg  (at 0s)
      frame_00002.jpg  (at 2s)
      frame_00003.jpg  (at 4s)
      ...
      frame_00300.jpg  (at 598s)


STEP 2: Segment Building
────────────────────

Input:
  frames/movie1/ (300 frames)
  segment_size: 8
  overlap: 0

Process:
  - Stride = 8 - 0 = 8
  - Segments: 300 / 8 = 37.5 → 38 segments

Output:
  Segment 1: [frame_00001.jpg, frame_00002.jpg, ..., frame_00008.jpg]
  Segment 2: [frame_00009.jpg, frame_00010.jpg, ..., frame_00016.jpg]
  ...
  Segment 38: [frame_00297.jpg, frame_00298.jpg, frame_00299.jpg, frame_00300.jpg]


STEP 3: Benchmark Execution
─────────────────────────

Models: 2 (Qwen2.5-VL, Qwen3-VL)
Quantizations: 3 (fp16, int8, 4bit)
Batch sizes: 3 (1, 4, 8)
Total tests: 2 × 3 × 3 = 18

For each test:
  1. Load model+quantization
  2. Repeat segment's first 8 frames to match batch_size
     - batch_size=1: use 1 frame
     - batch_size=4: use 4 frames
     - batch_size=8: use 8 frames
  3. Run inference
  4. Measure metrics
  5. Save to CSV
  6. Unload model


STEP 4: Results Format
─────────────────────

CSV Columns:
  timestamp: 2024-05-14T10:30:45.123456
  model_name: Qwen/Qwen2.5-VL-7B-Instruct
  quantization: fp16
  batch_size: 4
  num_frames: 4
  ttft_seconds: 0.612400
  tokens_per_second: 52.15
  total_latency_seconds: 2.845600
  tokens_generated: 156
  memory_used_mb: 13012.4
  peak_memory_mb: 13567.8


STEP 5: Report Format
────────────────────

markdown report.md:
  # VLM Benchmark Report
  
  ## Models Tested
  - Qwen/Qwen2.5-VL-7B-Instruct
  - Qwen/Qwen3-VL-7B-Instruct
  
  ## Results
  
  ### Model Comparison (Single Image)
  | Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) |
  |-------|--------------|----------|------------|-------------|
  | Qwen2.5VL | fp16 | 0.5432 | 45.23 | 2.1234 |
  | Qwen2.5VL | int8 | 0.6123 | 42.15 | 2.3456 |
  ...
  
  ## Key Findings
  Fastest TTFT: Qwen2.5VL (fp16, batch=1) → 0.5432s
  Best Throughput: Qwen2.5VL (fp16, batch=8) → 58.92 tokens/sec

Charts:
  chart_ttft.png: Visual TTFT comparison
  chart_throughput.png: Visual throughput comparison
"""


# ============================================================
# CONFIGURATION EXAMPLES
# ============================================================

"""
EXAMPLE 1: Quick Benchmark (2 models, 2 quants, 2 batches)
─────────────────────────────────────────────────────────

pipeline_config.py:

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
]

QUANTIZATION_MODES = ["fp16", "int8"]
BATCH_SIZES = [1, 4]

FRAME_EXTRACTION = {"frames_per_second": 1.0}  # 1 frame/sec
SEGMENT_CONFIG = {"segment_size": 4}

Execution time: ~5-10 minutes
Total tests: 2 × 2 × 2 = 8


EXAMPLE 2: Comprehensive Benchmark (3 models, 3 quants, 3 batches)
──────────────────────────────────────────────────────────────

pipeline_config.py:

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
]

QUANTIZATION_MODES = ["fp16", "int8", "4bit"]
BATCH_SIZES = [1, 4, 8]

FRAME_EXTRACTION = {"frames_per_second": 0.5}  # 1 frame/2sec
SEGMENT_CONFIG = {"segment_size": 8}

Execution time: ~30-60 minutes
Total tests: 2 × 3 × 3 = 18


EXAMPLE 3: Memory-Constrained (single model, low-memory quants)
───────────────────────────────────────────────────────────────

pipeline_config.py:

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
]

QUANTIZATION_MODES = ["4bit", "int8"]
BATCH_SIZES = [1]

FRAME_EXTRACTION = {"frames_per_second": 0.25}  # 1 frame/4sec
SEGMENT_CONFIG = {"segment_size": 1}

Execution time: ~5 minutes
GPU RAM needed: 4-10GB
"""


# ============================================================
# MEMORY USAGE BY CONFIGURATION
# ============================================================

"""
Model: Qwen2.5-VL-7B-Instruct
Batch Size: 1 frame

FP16:     ~12-14 GB (fastest)
INT8:     ~8-10 GB  (balanced)
4BIT:     ~4-6 GB   (slowest)

Batch Size: 4 frames (increases linearly)
FP16:     ~13-15 GB
INT8:     ~9-11 GB
4BIT:     ~5-7 GB

Batch Size: 8 frames
FP16:     ~14-16 GB
INT8:     ~10-12 GB
4BIT:     ~6-8 GB

CPU-only mode: 20-30+ GB RAM (NOT RECOMMENDED)
"""


# ============================================================
# PERFORMANCE METRICS EXPLAINED
# ============================================================

"""
TTFT (Time To First Token)
──────────────────────────
Time from generation start until the first token appears.
Measures model's responsiveness.

Values: 0.5432 seconds
Lower is better.
Typical range: 0.4 - 1.5 seconds

Use case: Real-time interactive systems

Tokens Per Second (Throughput)
──────────────────────────────
Number of tokens generated per second after first token.
Measures sustained generation speed.

Values: 45.23 tokens/sec
Higher is better.
Typical range: 30 - 100 tokens/sec

Use case: Batch processing, bulk analysis

Total Latency
─────────────
Total time from request to complete response.
Includes: tokenization, inference, output

Values: 2.1234 seconds
Lower is better.
Typical range: 1.5 - 10 seconds

Use case: Overall system performance

Tokens Generated
────────────────
Number of tokens in the output.
Reflects output length/detail.

Values: 87 tokens
Variable (depends on prompt).
Typical range: 50 - 500 tokens

Use case: Output quality assessment
"""


# ============================================================
# KEY INSIGHTS FOR OPTIMIZATION
# ============================================================

"""
Quantization Trade-offs
───────────────────────
FP16:   Fast (1x), high quality, high VRAM
INT8:   Slightly slower (0.95x), good quality, medium VRAM
4BIT:   Slower (0.8x), acceptable quality, low VRAM

Recommendation: FP16 if VRAM available, INT8 for balance, 4BIT for constraints

Batch Size Impact
─────────────────
- Batch 1:  High TTFT, low throughput  → Use for interactive/real-time
- Batch 4:  Medium TTFT, medium throughput → Balanced
- Batch 8:  Longer TTFT, high throughput → Use for batch processing

Segment Size Impact
───────────────────
Smaller segments: More individual inferences (slower overall)
Larger segments: Fewer inferences, better batch efficiency

Frame Sampling Rate
───────────────────
Higher FPS: More frames, better temporal resolution
Lower FPS: Fewer frames, faster processing

Model Selection
───────────────
Qwen2.5-VL: Stable, well-tested, good balance
Qwen3-VL: Newer, potentially better accuracy, check compatibility
"""


# ============================================================
# FILES IN THE PIPELINE
# ============================================================

"""
NEW FILES CREATED:

Backend/benchmark/
├── pipeline_config.py              [Config] Main configuration file
├── frame_extractor.py              [Step 1] Extract frames from videos
├── segment_builder.py              [Step 2] Group frames into segments
├── vlm_processor_segment.py        [Step 3] VLM model loading & inference
├── benchmark_runner.py             [Step 4] Main orchestrator
├── benchmark_metrics.py            [Utility] Metrics definitions
├── report_generator.py             [Step 5] Generate markdown report
├── README.md                       [Doc] Complete documentation
├── WORKFLOW.md                     [Doc] Step-by-step workflow
└── PIPELINE_OVERVIEW.md            [Doc] This file

LEGACY FILES (Still present):
├── config.yaml                     [Old] YAML config (superseded by pipeline_config.py)
├── benchmark_qwen.py               [Old] Old single-model benchmark
├── metrics.py                      [Old] Old metrics module
├── test_images/                    [Old] Test images folder

AUTO-CREATED DIRECTORIES:
├── videos/                         [Input] Add your MP4 files here
├── frames/                         [Output] Extracted frames
└── benchmark_results/              [Output] Results CSV and report
"""
