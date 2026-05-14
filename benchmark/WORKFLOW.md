"""
PIPELINE WORKFLOW - Step-by-step guide for benchmarking VLM models

This file shows the complete workflow from videos to benchmark report.
"""

# ============================================================
# STEP 0: SETUP
# ============================================================

# 1. Create videos folder and add your MP4 files
mkdir videos
cp /path/to/your/videos/*.mp4 videos/

# 2. Verify your configuration
#    Edit Backend/benchmark/pipeline_config.py to customize:
#    - MODELS: Which Qwen models to test
#    - QUANTIZATION_MODES: fp16, int8, 4bit
#    - BATCH_SIZES: 1, 4, 8, etc.
#    - SEGMENT_CONFIG: segment_size, overlap
#    - FRAME_EXTRACTION: frames_per_second

# 3. Install dependencies (if not already done)
pip install -r Backend/requirements.txt


# ============================================================
# STEP 1: EXTRACT FRAMES (RUN ONCE!)
# ============================================================

# Frames are extracted once and reused for all benchmarks

cd Backend

python -m benchmark.frame_extractor \
    --video_folder ./videos \
    --output_folder ./frames \
    --fps 0.5 \
    --verbose

# This will create:
# frames/
#   video1/
#     frame_00001.jpg
#     frame_00002.jpg
#     ...
#   video2/
#     frame_00001.jpg
#     ...


# ============================================================
# STEP 2: RUN BENCHMARKS
# ============================================================

# Automatic workflow:
# 1. Check if frames exist (skip extraction if already done)
# 2. Build segments from frames
# 3. Load models (one at a time to save memory)
# 4. Run inference on all quantization/batch combinations
# 5. Save results to CSV

python -m benchmark.benchmark_runner

# Output: benchmark_results/results.csv
# Contains columns:
#   - timestamp
#   - model_name
#   - quantization
#   - batch_size
#   - num_frames
#   - ttft_seconds
#   - tokens_per_second
#   - total_latency_seconds
#   - tokens_generated
#   - memory_used_mb
#   - peak_memory_mb


# ============================================================
# STEP 3: GENERATE REPORT
# ============================================================

python -m benchmark.report_generator \
    --results benchmark_results/results.csv \
    --output benchmark_results/benchmark_report.md

# Output files:
#   - benchmark_results/benchmark_report.md (markdown report with tables)
#   - benchmark_results/chart_ttft.png (TTFT comparison chart)
#   - benchmark_results/chart_throughput.png (throughput comparison chart)


# ============================================================
# STEP 4: ANALYZE RESULTS
# ============================================================

# Open the report
cat benchmark_results/benchmark_report.md

# Review key findings:
# - Fastest TTFT (Time To First Token)
# - Best Throughput (Tokens Per Second)
# - Fastest Total Latency
# - Impact of quantization modes
# - Impact of batch sizes

# View charts for visual comparison
# - chart_ttft.png: Compare TTFT across models/quantizations
# - chart_throughput.png: Compare throughput across models/quantizations


# ============================================================
# ADVANCED: RE-RUN WITH DIFFERENT CONFIG
# ============================================================

# Edit pipeline_config.py to change:
# - MODELS: Add/remove models
# - BATCH_SIZES: Test different batch sizes
# - QUANTIZATION_MODES: Test different quantizations
# - SEGMENT_CONFIG: Change segment size or overlap
# - ANALYSIS_PROMPT: Use different prompt

# Then re-run benchmarks:
python -m benchmark.benchmark_runner

# New results will be appended to benchmark_results/results.csv
# Regenerate report:
python -m benchmark.report_generator


# ============================================================
# TROUBLESHOOTING
# ============================================================

# Q: "No video files found"
# A: Create videos/ folder and add MP4 files
#    python -m benchmark.frame_extractor --video_folder ./videos

# Q: "CUDA out of memory"
# A: Reduce batch sizes or use 4-bit quantization
#    Edit pipeline_config.py: BATCH_SIZES = [1, 2, 4]
#    Edit pipeline_config.py: QUANTIZATION_MODES = ["4bit"]

# Q: "Model not found"
# A: Check HuggingFace model name in pipeline_config.py
#    Ensure internet connection for model download

# Q: "No frames found"
# A: Run frame_extractor first
#    python -m benchmark.frame_extractor --video_folder ./videos

# Q: "matplotlib import error"
# A: pip install matplotlib


# ============================================================
# EXPECTED OUTPUT
# ============================================================

# results.csv example:
"""
timestamp,model_name,quantization,batch_size,num_frames,ttft_seconds,tokens_per_second,total_latency_seconds,tokens_generated
2024-05-14T10:30:45.123456,Qwen/Qwen2.5-VL-7B-Instruct,fp16,1,1,0.543200,45.23,2.123400,87
2024-05-14T10:31:20.456789,Qwen/Qwen2.5-VL-7B-Instruct,fp16,4,4,0.612400,52.15,2.845600,156
2024-05-14T10:32:15.789012,Qwen/Qwen2.5-VL-7B-Instruct,fp16,8,8,0.734500,58.92,3.456700,218
2024-05-14T10:33:05.234567,Qwen/Qwen2.5-VL-7B-Instruct,int8,1,1,0.612300,42.15,2.345600,85
...
"""

# benchmark_report.md example sections:
"""
# VLM Benchmark Report

## Models Tested
- Qwen/Qwen2.5-VL-7B-Instruct
- Qwen/Qwen3-VL-7B-Instruct

## Quantization Modes
- FP16
- INT8
- 4BIT

## Results

### Model Comparison (Single Image)
| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) | Tokens |
|-------|--------------|----------|------------|-------------|--------|
| Qwen2.5VL | fp16 | 0.5432 | 45.23 | 2.1234 | 87 |
| Qwen2.5VL | int8 | 0.6123 | 42.15 | 2.3456 | 85 |
...

## Key Findings

**Fastest TTFT**: Qwen2.5VL (fp16, batch=1) → 0.5432s
**Best Throughput**: Qwen2.5VL (fp16, batch=8) → 58.92 tokens/sec
**Fastest Total Latency**: Qwen3VL (4bit, batch=1) → 1.9876s
"""


# ============================================================
# PERFORMANCE TIPS
# ============================================================

# 1. First extraction only
#    Frames are extracted once and cached
#    Subsequent runs reuse the same frames

# 2. Memory optimization
#    Use 4-bit quantization for low-memory systems (4-6GB VRAM)
#    Use INT8 for balanced speed/memory (8-10GB VRAM)
#    Use FP16 for best speed (12-14GB VRAM)

# 3. Batch size tradeoff
#    Larger batches = higher throughput but higher latency
#    Use batch_size=1 for latency-sensitive applications
#    Use batch_size=8 for throughput-optimized scenarios

# 4. Model selection
#    Qwen2.5-VL is stable and well-tested
#    Qwen3-VL is newer with potentially better results
#    Choose based on your accuracy requirements

# 5. Frame sampling rate
#    0.5 fps = 1 frame every 2 seconds (sparse)
#    1.0 fps = 1 frame per second (normal)
#    2.0 fps = 2 frames per second (dense)
#    Choose based on your video content and computational budget


# ============================================================
# INTEGRATION WITH EXISTING PIPELINE
# ============================================================

# The benchmark system is COMPLETELY SEPARATE from existing pipeline
#
# Existing pipeline (UNCHANGED):
#   main.py → chunker.py → sampler.py → vlm_worker.py → vlm_processor.py
#
# New benchmark pipeline:
#   frame_extractor.py → benchmark_runner.py → report_generator.py
#
# Both can run simultaneously without conflicts!


# ============================================================
# FILE STRUCTURE
# ============================================================

# Backend/
# ├── benchmark/
# │   ├── pipeline_config.py           # Configuration (edit this!)
# │   ├── frame_extractor.py           # Step 1: Extract frames
# │   ├── segment_builder.py           # Build segments from frames
# │   ├── vlm_processor_segment.py     # VLM model loading & inference
# │   ├── benchmark_runner.py          # Step 2: Run benchmarks
# │   ├── benchmark_metrics.py         # Metrics calculations
# │   ├── report_generator.py          # Step 3: Generate report
# │   └── README.md                    # Full documentation
# │
# ├── videos/                           # INPUT: Your MP4 files (create this)
# ├── frames/                           # OUTPUT: Extracted frames (auto-created)
# └── benchmark_results/                # OUTPUT: Results & report (auto-created)
#     ├── results.csv
#     ├── benchmark_report.md
#     ├── chart_ttft.png
#     └── chart_throughput.png


# ============================================================
# COMPLETE WORKFLOW SUMMARY
# ============================================================

echo "1. Add videos to videos/ folder"
echo "2. python -m benchmark.frame_extractor"
echo "3. python -m benchmark.benchmark_runner"
echo "4. python -m benchmark.report_generator"
echo "5. cat benchmark_results/benchmark_report.md"
echo ""
echo "Done! Benchmark results are ready."
