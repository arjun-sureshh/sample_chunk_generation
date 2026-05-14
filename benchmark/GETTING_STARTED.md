"""
GETTING STARTED - VLM Benchmarking Pipeline

Quick reference guide to run benchmarks in 5 minutes.
"""

# ============================================================
# 5-MINUTE QUICK START
# ============================================================

# Step 1: Add your videos
mkdir Backend/videos
cp /path/to/your/*.mp4 Backend/videos/
#
# Supported formats: MP4, AVI, MKV, MOV, FLV
# Recommendation: 2-3 short videos (1-5 minutes each)

# Step 2: Extract frames (run once)
cd Backend
python -m benchmark.frame_extractor --video_folder ./videos --fps 0.5
#
# This creates frames/ folder with extracted images
# Takes ~1-2 minutes for 5-minute videos at 0.5 fps

# Step 3: Run benchmarks
python -m benchmark.benchmark_runner
#
# Default config tests:
# - 2 models (Qwen2.5-VL, Qwen3-VL)
# - 3 quantizations (FP16, INT8, 4BIT)
# - 3 batch sizes (1, 4, 8)
# Total: 18 benchmark runs (~15-30 minutes depending on GPU)

# Step 4: Generate report
python -m benchmark.report_generator
#
# Creates markdown report with tables and charts

# Step 5: View results
cat benchmark_results/benchmark_report.md


# ============================================================
# CONFIGURATION CUSTOMIZATION
# ============================================================

# For QUICK TESTING (5 tests, ~5 minutes):
# Edit Backend/benchmark/pipeline_config.py:

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
]

QUANTIZATION_MODES = ["fp16"]
BATCH_SIZES = [1, 4]

FRAME_EXTRACTION = {"frames_per_second": 1.0}


# For LOW MEMORY (4-6GB GPU):
# Edit Backend/benchmark/pipeline_config.py:

QUANTIZATION_MODES = ["4bit", "int8"]
BATCH_SIZES = [1]

# Then run benchmarks as usual


# For COMPREHENSIVE TESTING (all combinations, ~1 hour):
# Edit Backend/benchmark/pipeline_config.py:

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
]

QUANTIZATION_MODES = ["fp16", "int8", "4bit"]
BATCH_SIZES = [1, 2, 4, 8]

# Then run benchmarks as usual


# ============================================================
# EXPECTED OUTPUT SAMPLES
# ============================================================

# results.csv (Tab-separated for clarity):
"""
timestamp                          model_name                              quantization  batch_size  num_frames  ttft_seconds  tokens_per_second  total_latency_seconds  tokens_generated
2024-05-14T10:30:45.123456        Qwen/Qwen2.5-VL-7B-Instruct            fp16           1           1           0.543200      45.23              2.123400               87
2024-05-14T10:31:20.456789        Qwen/Qwen2.5-VL-7B-Instruct            fp16           4           4           0.612400      52.15              2.845600               156
2024-05-14T10:32:15.789012        Qwen/Qwen2.5-VL-7B-Instruct            fp16           8           8           0.734500      58.92              3.456700               218
"""

# benchmark_report.md (Markdown format):
"""
# VLM Benchmark Report
Generated: 2024-05-14 10:45:30

## Summary
Tested 2 models across 3 quantization modes and 3 batch sizes.

## Models Tested
- Qwen/Qwen2.5-VL-7B-Instruct
- Qwen/Qwen3-VL-7B-Instruct

## Results

### Model Comparison (Batch Size = 1)
| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) | Tokens |
|-------|--------------|----------|------------|-------------|--------|
| Qwen2.5VL | FP16 | 0.5432 | 45.23 | 2.1234 | 87 |
| Qwen2.5VL | INT8 | 0.6123 | 42.15 | 2.3456 | 85 |
| Qwen2.5VL | 4BIT | 0.7234 | 35.89 | 3.0123 | 83 |

### Key Findings
**Fastest TTFT**: Qwen2.5VL (FP16, batch=1) → 0.5432s
**Best Throughput**: Qwen2.5VL (FP16, batch=8) → 58.92 tokens/sec
**Best Latency**: Qwen3VL (4BIT, batch=1) → 1.9876s
"""


# ============================================================
# TROUBLESHOOTING
# ============================================================

Problem: "No video files found"
Solution: 
  1. Create videos folder: mkdir Backend/videos
  2. Copy videos: cp /path/*.mp4 Backend/videos/
  3. Verify: ls Backend/videos/

Problem: "CUDA out of memory"
Solution:
  1. Reduce batch sizes (change BATCH_SIZES = [1])
  2. Use 4-bit quantization (change QUANTIZATION_MODES = ["4bit"])
  3. Extract fewer frames (change fps = 2.0)

Problem: "Model not found on HuggingFace"
Solution:
  1. Check model name in pipeline_config.py
  2. Verify internet connection
  3. Models must exist on huggingface.co/Qwen

Problem: "No frames found"
Solution:
  1. Run extraction: python -m benchmark.frame_extractor
  2. Check output: ls frames/
  3. Verify videos folder has files: ls videos/

Problem: "matplotlib not found"
Solution:
  pip install matplotlib

Problem: "Module not found"
Solution:
  cd Backend
  pip install -r requirements.txt


# ============================================================
# CHOOSING OPTIMAL CONFIGURATION
# ============================================================

For LATENCY-CRITICAL (interactive systems):
  - Use: batch_size=1, FP16 quantization
  - Minimize TTFT at cost of throughput
  - Trade: Higher VRAM, lower output rate

For THROUGHPUT-OPTIMIZED (batch processing):
  - Use: batch_size=8, FP16 quantization
  - Maximize tokens/sec for high volume
  - Trade: Higher latency per request, high VRAM

For MEMORY-CONSTRAINED (mobile, edge):
  - Use: batch_size=1, 4BIT quantization
  - Minimize memory usage (4-6GB)
  - Trade: Slower speed, longer latency

For BALANCED (general purpose):
  - Use: batch_size=4, INT8 quantization
  - Balance speed and memory (8-10GB)
  - Trade: Good speed, medium memory

For QUICK TESTING:
  - Use: 1 model, 1 quantization, 1 batch size
  - Fast execution (~5 minutes)
  - Trade: Limited comparison data


# ============================================================
# HARDWARE REQUIREMENTS
# ============================================================

RECOMMENDED:
- GPU: NVIDIA RTX 3090 or RTX 4090 (24GB VRAM)
- CPU: Intel Core Ultra 285H or AMD Ryzen 9
- RAM: 32GB
- Storage: 20GB (for frames + models)

MINIMUM:
- GPU: 8GB VRAM (INT8 quantization)
- CPU: 8-core processor
- RAM: 16GB
- Storage: 10GB

LOW MEMORY:
- GPU: 4GB VRAM (4BIT quantization)
- CPU: 4-core processor
- RAM: 8GB
- Storage: 5GB

CPU-ONLY (NOT RECOMMENDED):
- RAM: 32GB+
- CPU: High-end multi-core processor
- Performance: ~10-20x slower than GPU


# ============================================================
# MONITORING DURING BENCHMARKS
# ============================================================

In a separate terminal:

# Watch GPU usage (NVIDIA):
watch -n 1 nvidia-smi

# Watch process:
ps aux | grep python

# Monitor system:
top -b -u $USER

# Expected GPU memory usage:
FP16:   12-14 GB (full utilization)
INT8:    8-10 GB (medium utilization)
4BIT:    4-6 GB (low utilization)

# Expected runtime:
Quick config (1 model, 1 quant, 1 batch):  ~5 minutes
Standard config (2 models, 3 quants, 3 batches): ~20-30 minutes
Full config (2+ models, 3 quants, 4+ batches):   ~1 hour


# ============================================================
# NEXT STEPS AFTER BENCHMARK
# ============================================================

1. ANALYZE RESULTS
   - Open benchmark_results/benchmark_report.md
   - Review comparison tables
   - Check key findings

2. CHOOSE OPTIMAL CONFIG
   - Decide: latency vs throughput vs memory
   - Select best model + quantization + batch combo

3. INTEGRATION
   - Use chosen config in your main pipeline
   - Update your vlm_processor.py with findings

4. FINE-TUNING (optional)
   - Run targeted benchmarks with variations
   - Test different segment sizes
   - Test different sampling rates (fps)

5. PRODUCTION DEPLOYMENT
   - Use results to configure your pipeline
   - Optimize for your specific use case
   - Monitor real-world performance


# ============================================================
# FILE LOCATIONS
# ============================================================

Configuration:
  Backend/benchmark/pipeline_config.py

Code:
  Backend/benchmark/frame_extractor.py
  Backend/benchmark/segment_builder.py
  Backend/benchmark/vlm_processor_segment.py
  Backend/benchmark/benchmark_runner.py
  Backend/benchmark/report_generator.py
  Backend/benchmark/benchmark_metrics.py

Documentation:
  Backend/benchmark/README.md (detailed)
  Backend/benchmark/WORKFLOW.md (step-by-step)
  Backend/benchmark/PIPELINE_OVERVIEW.md (architecture)
  Backend/benchmark/GETTING_STARTED.md (this file)

Input/Output:
  Backend/videos/ ← Add your videos here
  Backend/frames/ → Extracted frames (auto-created)
  Backend/benchmark_results/ → Results (auto-created)
    - results.csv (raw data)
    - benchmark_report.md (report)
    - chart_ttft.png (TTFT chart)
    - chart_throughput.png (throughput chart)


# ============================================================
# COMMAND REFERENCE
# ============================================================

Extract frames (once):
  python -m benchmark.frame_extractor \
    --video_folder ./videos \
    --output_folder ./frames \
    --fps 0.5 \
    --verbose

Run benchmarks:
  python -m benchmark.benchmark_runner

Generate report:
  python -m benchmark.report_generator \
    --results benchmark_results/results.csv \
    --output benchmark_results/benchmark_report.md

View report:
  cat benchmark_results/benchmark_report.md

View results CSV:
  cat benchmark_results/results.csv

View charts:
  # On Windows
  start benchmark_results/chart_ttft.png
  # On Linux
  xdg-open benchmark_results/chart_ttft.png


# ============================================================
# COMMON SCENARIOS
# ============================================================

SCENARIO 1: "I want quick results (5 minutes)"
─────────────────────────────────────────────
1. Create 1-2 short videos in videos/
2. Edit pipeline_config.py:
   MODELS = [{"name": "Qwen/Qwen2.5-VL-7B-Instruct"}]
   QUANTIZATION_MODES = ["fp16"]
   BATCH_SIZES = [1]
3. python -m benchmark.frame_extractor
4. python -m benchmark.benchmark_runner
5. python -m benchmark.report_generator

SCENARIO 2: "I have limited VRAM (4-6GB)"
──────────────────────────────────────────
1. Edit pipeline_config.py:
   QUANTIZATION_MODES = ["4bit"]
   BATCH_SIZES = [1]
2. python -m benchmark.frame_extractor
3. python -m benchmark.benchmark_runner

SCENARIO 3: "I want comprehensive analysis (1 hour)"
──────────────────────────────────────────────────────
1. Create multiple videos in videos/
2. Use default pipeline_config.py (tests 2 models × 3 quants × 3 batches)
3. python -m benchmark.frame_extractor
4. python -m benchmark.benchmark_runner  # ~30-60 minutes
5. python -m benchmark.report_generator

SCENARIO 4: "I want to test a new model"
──────────────────────────────────────────
1. Edit pipeline_config.py, add to MODELS:
   {"name": "Qwen/Qwen3-VL-7B-Instruct"}
2. python -m benchmark.benchmark_runner
3. python -m benchmark.report_generator


# ============================================================
# SUCCESS CHECKLIST
# ============================================================

Before running benchmarks:
☐ Videos added to Backend/videos/
☐ pipeline_config.py reviewed
☐ Dependencies installed (pip install -r Backend/requirements.txt)
☐ Sufficient VRAM for chosen quantization mode
☐ Sufficient disk space (~10GB for frames + results)

After frame extraction:
☐ frames/ folder created
☐ Subdirectories match video names
☐ frame_XXXXX.jpg files exist in each subdirectory

After benchmarks:
☐ benchmark_results/results.csv has data
☐ No errors in console output
☐ CSV has all expected columns

After report generation:
☐ benchmark_results/benchmark_report.md created
☐ chart_ttft.png generated
☐ chart_throughput.png generated
☐ Report contains comparison tables
☐ Key findings section shows results


# That's it! You're ready to benchmark VLMs.
"""
