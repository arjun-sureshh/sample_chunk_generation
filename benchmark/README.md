# VLM Benchmarking Pipeline

Complete end-to-end benchmarking system for Vision Language Models (VLMs) using frames extracted from retail store videos.

## Overview

This pipeline measures the performance of Qwen VLM models across different quantization modes and batch sizes using real video frames. Frames are extracted once and reused across all benchmark tests.

```
videos/ (your input videos)
   ↓
[1] frame_extractor.py  (extract frames once)
   ↓
frames/ (extracted frames, organized by video)
   ↓
[2] segment_builder.py  (group frames into segments)
   ↓
[3] benchmark_runner.py (run benchmarks on all model/quant/batch combinations)
   ↓
benchmark_results/
   ├── results.csv     (raw benchmark data)
   ├── report.md       (markdown report)
   ├── chart_ttft.png  (TTFT comparison)
   └── chart_throughput.png (throughput comparison)
   ↓
[4] report_generator.py (generate report from results.csv)
```

## Components

### 1. Frame Extractor
**File**: `frame_extractor.py`

Extracts frames from all videos in a folder. This is done **once** and frames are reused for all benchmarks.

```bash
python frame_extractor.py \
  --video_folder ./videos \
  --output_folder ./frames \
  --fps 0.5 \
  --max_frames None
```

**Parameters**:
- `--video_folder`: Folder containing MP4/AVI/MKV files
- `--output_folder`: Where to save extracted frames
- `--fps`: Sampling rate (0.5 = 1 frame every 2 seconds)
- `--max_frames`: Maximum frames per video (None = all)

**Output**: `frames/<video_name>/frame_XXXXX.jpg`

### 2. Segment Builder
**File**: `segment_builder.py`

Groups extracted frames into segments (batches) for VLM processing.

**Key Class**: `SegmentInfo`
- Represents a group of frames from same video
- Contains frame paths and metadata

**Usage**:
```python
from segment_builder import build_segments_from_folder

segments, stats = build_segments_from_folder(
    frames_folder="./frames",
    segment_size=8,    # frames per segment
    overlap=0          # overlapping frames
)

for segment in segments:
    print(segment.segment_id, segment.num_frames)
```

### 3. VLM Processor (Segment-based)
**File**: `vlm_processor_segment.py`

Loads Qwen models with configurable quantization and processes frame segments.

**Quantization Modes**:
- `fp16` - FP16 (faster, ~12GB VRAM)
- `int8` - 8-bit integer quantization (~8GB VRAM)
- `4bit` - 4-bit quantization (~4GB VRAM)

**Usage**:
```python
from vlm_processor_segment import SegmentVLMProcessor

processor = SegmentVLMProcessor(
    model_name="Qwen/Qwen2.5-VL-7B-Instruct",
    quantization="fp16",
    max_tokens=200
)

result = processor.process_segment(
    frame_paths=["/path/to/frame_1.jpg", "/path/to/frame_2.jpg"],
    prompt="Analyze these frames..."
)
```

**Returns**:
```python
{
    "ttft_seconds": 0.543,
    "tokens_per_second": 45.23,
    "total_latency_seconds": 2.123,
    "tokens_generated": 87,
    "memory_used_mb": 12543.2,
    "peak_memory_mb": 13245.6
}
```

### 4. Benchmark Runner
**File**: `benchmark_runner.py`

Main orchestrator that:
1. Verifies frames are extracted (or extracts them)
2. Builds segments from frames
3. Iterates through all model/quantization/batch combinations
4. Runs inference and collects metrics
5. Saves results to CSV

**Configuration**: Uses `pipeline_config.py`

**Usage**:
```bash
cd Backend
python -m benchmark.benchmark_runner
```

**Output**: `benchmark_results/results.csv`

### 5. Benchmark Metrics
**File**: `benchmark_metrics.py`

Metrics collection and computation.

**Metrics Tracked**:
- **TTFT** (Time To First Token): Time from generation start to first token (lower = better)
- **Tokens/sec**: Generation speed (higher = better)
- **Total Latency**: End-to-end inference time (lower = better)
- **Tokens Generated**: Output length
- **Memory Usage**: GPU/CPU memory consumption

### 6. Report Generator
**File**: `report_generator.py`

Reads `results.csv` and generates:
- Markdown report with comparison tables
- Charts (TTFT, throughput comparison)
- Key findings summary

**Usage**:
```bash
python benchmark/report_generator.py \
  --results benchmark_results/results.csv \
  --output benchmark_results/benchmark_report.md
```

## Configuration

**File**: `pipeline_config.py`

```python
# Video and Frame Paths
VIDEO_FOLDER = "./videos"
FRAMES_OUTPUT_FOLDER = "./frames"

# Frame Extraction
FRAME_EXTRACTION = {
    "frames_per_second": 0.5,  # 1 frame every 2 seconds
}

# Segment Configuration
SEGMENT_CONFIG = {
    "segment_size": 8,    # frames per segment
    "overlap": 0,         # overlapping frames
}

# Models to Test
MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
]

# Quantization Modes
QUANTIZATION_MODES = ["fp16", "int8", "4bit"]

# Batch Sizes
BATCH_SIZES = [1, 4, 8]

# Analysis Prompt
ANALYSIS_PROMPT = """Analyze these retail store frames. Summarize:
- Customer activities
- Staff members
- Notable products
- Overall atmosphere"""
```

## Quick Start

### 1. Prepare Videos
```bash
# Create videos folder
mkdir videos
cp /path/to/*.mp4 videos/
```

### 2. Extract Frames (Run Once!)
```bash
cd Backend
python -m benchmark.frame_extractor \
  --video_folder ./videos \
  --output_folder ./frames \
  --fps 0.5
```

This creates:
```
frames/
  video1/
    frame_00001.jpg
    frame_00002.jpg
    ...
  video2/
    frame_00001.jpg
    ...
```

### 3. Run Benchmarks
```bash
python -m benchmark.benchmark_runner
```

Output: `benchmark_results/results.csv`

### 4. Generate Report
```bash
python -m benchmark.report_generator
```

Output: `benchmark_results/benchmark_report.md` + charts

## Example Results

### results.csv
```csv
timestamp,model_name,quantization,batch_size,num_frames,ttft_seconds,tokens_per_second,total_latency_seconds,tokens_generated
2024-05-14T10:30:45.123456,Qwen/Qwen2.5-VL-7B-Instruct,fp16,1,1,0.543200,45.23,2.123400,87
2024-05-14T10:31:20.456789,Qwen/Qwen2.5-VL-7B-Instruct,fp16,4,4,0.612400,52.15,2.845600,156
...
```

### benchmark_report.md
```
# VLM Benchmark Report

## Models Tested
- Qwen/Qwen2.5-VL-7B-Instruct
- Qwen/Qwen3-VL-7B-Instruct

## Results

### Model Comparison (Single Image)
| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) | Tokens |
|-------|--------------|----------|------------|-------------|--------|
| Qwen2.5VL | fp16 | 0.5432 | 45.23 | 2.1234 | 87 |
| Qwen2.5VL | int8 | 0.6123 | 42.15 | 2.3456 | 85 |

## Key Findings
**Fastest TTFT**: Qwen2.5VL (fp16, batch=1) → 0.5432s
**Best Throughput**: Qwen2.5VL (fp16, batch=8) → 58.92 tokens/sec
```

## Hardware Requirements

**Recommended**:
- GPU: NVIDIA RTX 3090 or equivalent (24GB VRAM)
- RAM: 32GB+
- CPU: Intel Core Ultra 285H or equivalent

**Minimum**:
- GPU: 6GB VRAM (4-bit quantization)
- RAM: 16GB
- CPU: Any modern multi-core processor

**CPU-Only Mode**:
- RAM: 32GB+
- No GPU (much slower, not recommended)

## Memory Usage by Quantization

| Quantization | Memory | Speed |
|--------------|--------|-------|
| FP16 | 12-14 GB | 1x (baseline) |
| INT8 | 8-10 GB | ~0.95x |
| 4BIT | 4-6 GB | ~0.8x |

## Performance Tips

1. **First run only**: Frame extraction happens automatically if needed
2. **Reuse frames**: Once extracted, frames are cached and reused
3. **Use FP16 for speed**: Minimal accuracy loss, ~2x faster than FP32
4. **Larger batches = Higher throughput**: But higher latency per frame
5. **Use 4-bit for low-memory systems**: Trade speed for memory
6. **Monitor GPU**: Use `nvidia-smi` to watch VRAM usage

## Troubleshooting

### "No video files found"
- Create `videos/` folder
- Add MP4/AVI/MKV files
- Ensure files are readable

### "CUDA out of memory"
- Reduce batch sizes in `pipeline_config.py`
- Use 4-bit quantization
- Extract fewer frames (increase `--fps` value)

### "Model not found"
- Check HuggingFace model name is correct
- Ensure HuggingFace_hub is installed
- Verify internet connection

### "No frames found"
- Run frame extraction first: `python -m benchmark.frame_extractor`
- Check `frames/` folder exists
- Verify frames were extracted successfully

## File Structure

```
Backend/
├── benchmark/
│   ├── __init__.py
│   ├── pipeline_config.py          # Configuration
│   ├── frame_extractor.py          # [Step 1] Extract frames
│   ├── segment_builder.py          # [Step 2] Build segments
│   ├── vlm_processor_segment.py    # VLM inference
│   ├── benchmark_metrics.py        # Metrics collection
│   ├── benchmark_runner.py         # [Step 3] Run benchmarks
│   ├── report_generator.py         # [Step 4] Generate report
│   ├── config.yaml                 # (Legacy) YAML config
│   ├── README.md                   # This file
│   ├── results.csv                 # Output
│   ├── test_images/                # Test images (if using old system)
│   └── frames/                     # Extracted frames (auto-created)
│
├── videos/                         # Input videos (create this folder)
│
└── benchmark_results/              # Output folder (auto-created)
    ├── results.csv
    ├── benchmark_report.md
    ├── chart_ttft.png
    └── chart_throughput.png
```

## Extending the Pipeline

### Add a New VLM Model
Edit `pipeline_config.py`:
```python
MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
    {"name": "YOUR-NEW-MODEL-HERE"},  # Add here
]
```

### Change Batch Sizes
Edit `pipeline_config.py`:
```python
BATCH_SIZES = [1, 2, 4, 8, 16]  # Add 16
```

### Adjust Frame Sampling
Edit `pipeline_config.py`:
```python
FRAME_EXTRACTION = {
    "frames_per_second": 0.25,  # 1 frame every 4 seconds (sparser)
}
```

### Add Custom Metrics
Edit `benchmark_metrics.py` to add new metric calculations.

## Integration with Existing Pipeline

This benchmarking system is **completely separate** from your existing video processing pipeline:

✓ Existing pipeline (`main.py` → `chunker.py` → `sampler.py` → etc.) **unchanged**  
✓ Benchmarking system runs independently  
✓ Both can run simultaneously without conflicts  
✓ Uses same dependencies, no new packages needed (except matplotlib for charts)

## References

- [Qwen VL Models](https://huggingface.co/Qwen)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [Intel NUC 285H](https://www.intel.com/content/www/us/en/products/details/nuc/kits/nuc-13.html)

## License

Same as parent project.

