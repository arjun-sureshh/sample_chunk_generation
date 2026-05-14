# VLM Benchmarking Pipeline - Quick Reference Card

## ONE-TIME SETUP
```bash
# 1. Create videos folder and add MP4 files
mkdir Backend/videos
cp /path/to/*.mp4 Backend/videos/

# 2. Install dependencies (if needed)
cd Backend
pip install -r requirements.txt
```

---

## RUN PIPELINE (3 commands)

### Step 1: Extract Frames (Run Once!)
```bash
cd Backend
python -m benchmark.frame_extractor --video_folder ./videos --fps 0.5
```
Output: `frames/<video_name>/frame_*.jpg`

### Step 2: Run Benchmarks
```bash
python -m benchmark.benchmark_runner
```
Output: `benchmark_results/results.csv`

### Step 3: Generate Report
```bash
python -m benchmark.report_generator
```
Output: 
- `benchmark_results/benchmark_report.md`
- `benchmark_results/chart_ttft.png`
- `benchmark_results/chart_throughput.png`

---

## EDIT CONFIGURATION (pipeline_config.py)

### Quick Benchmark (5 min)
```python
MODELS = [{"name": "Qwen/Qwen2.5-VL-7B-Instruct"}]
QUANTIZATION_MODES = ["fp16"]
BATCH_SIZES = [1, 4]
```

### Low Memory (4-6GB GPU)
```python
QUANTIZATION_MODES = ["4bit", "int8"]
BATCH_SIZES = [1]
```

### Comprehensive (1 hour)
```python
MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct"},
    {"name": "Qwen/Qwen3-VL-7B-Instruct"},
]
QUANTIZATION_MODES = ["fp16", "int8", "4bit"]
BATCH_SIZES = [1, 2, 4, 8]
```

### Change Frame Sampling
```python
FRAME_EXTRACTION = {
    "frames_per_second": 0.5,    # 1 frame every 2 seconds
    "max_frames_per_video": None
}
```

---

## METRICS EXPLAINED

| Metric | Meaning | Better | Range |
|--------|---------|--------|-------|
| TTFT (s) | Time to first token | Lower | 0.4-1.5 |
| Tokens/sec | Generation speed | Higher | 30-100 |
| Latency (s) | Total time | Lower | 1.5-10 |
| Tokens | Output length | Depends | 50-500 |
| Memory (MB) | GPU usage | Lower | 4000-14000 |

---

## INTERPRETING RESULTS

**For Real-time Systems**
→ Choose LOW TTFT (time to first token)
→ Prefer: FP16, Batch=1

**For Batch Processing**
→ Choose HIGH Throughput (tokens/sec)
→ Prefer: FP16, Batch=8

**For Memory-Constrained**
→ Choose LOW Memory
→ Prefer: 4BIT, Batch=1

**Balanced Use**
→ Prefer: INT8, Batch=4

---

## TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| "No videos found" | Create `videos/` folder with MP4 files |
| "CUDA out of memory" | Use 4-bit quantization or batch_size=1 |
| "Model not found" | Check Qwen model name on HuggingFace |
| "No frames found" | Run `frame_extractor` first |
| "matplotlib error" | `pip install matplotlib` |

---

## OUTPUT FILES

| File | Contains |
|------|----------|
| `results.csv` | Raw benchmark data (all runs) |
| `benchmark_report.md` | Markdown report with tables |
| `chart_ttft.png` | TTFT comparison chart |
| `chart_throughput.png` | Throughput comparison chart |

---

## HARDWARE GUIDE

| Config | GPU VRAM | Speed | Use Case |
|--------|----------|-------|----------|
| FP16 | 12-14 GB | 1.0x | Best speed |
| INT8 | 8-10 GB | 0.95x | Balanced |
| 4BIT | 4-6 GB | 0.8x | Low memory |
| CPU | 32+ GB RAM | 0.1x | Not recommended |

---

## FILE LOCATIONS

```
Backend/
├── videos/                    ← Add MP4 files here
├── frames/                    ← Auto-extracted frames
├── benchmark_results/         ← Results output
│   ├── results.csv
│   ├── benchmark_report.md
│   ├── chart_ttft.png
│   └── chart_throughput.png
└── benchmark/
    ├── pipeline_config.py     ← Edit configuration
    ├── frame_extractor.py     ← Step 1
    ├── benchmark_runner.py    ← Step 2
    ├── report_generator.py    ← Step 3
    └── README.md
```

---

## WORKFLOW FLOWCHART

```
videos/ (your MP4 files)
    ↓
python frame_extractor.py
    ↓
frames/ (extracted images)
    ↓
python benchmark_runner.py
    ↓
results.csv (raw metrics)
    ↓
python report_generator.py
    ↓
benchmark_report.md + charts
```

---

## KEY COMMANDS

```bash
# Extract frames (1-2 min per 5-min video)
python -m benchmark.frame_extractor --fps 0.5

# Run benchmarks (depends on config)
python -m benchmark.benchmark_runner

# Generate report (< 1 min)
python -m benchmark.report_generator

# View results
cat benchmark_results/benchmark_report.md

# Monitor GPU (in another terminal)
watch -n 1 nvidia-smi
```

---

## TYPICAL PERFORMANCE

| Config | TTFT | Tokens/sec | Latency | Mem |
|--------|------|-----------|---------|-----|
| FP16, Batch=1 | 0.54s | 45 t/s | 2.1s | 12GB |
| FP16, Batch=4 | 0.61s | 52 t/s | 2.8s | 13GB |
| FP16, Batch=8 | 0.73s | 59 t/s | 3.5s | 14GB |
| INT8, Batch=1 | 0.61s | 42 t/s | 2.3s | 8GB |
| 4BIT, Batch=1 | 0.72s | 36 t/s | 3.0s | 4GB |

*Note: Actual values depend on model, GPU, and video content*

---

## TIPS & TRICKS

✓ **First extraction only**: Frames are cached and reused  
✓ **Batch size trade-off**: Larger batch = higher throughput but higher latency  
✓ **Memory optimization**: Use 4-bit for constrained systems  
✓ **Quick testing**: Use 1 model, 1 quantization, 1 batch size  
✓ **Warm up**: Run one inference before measuring for stable metrics  

---

## EXPECTED DURATION

- Frame extraction: 1-2 min per 5-min video at 0.5 fps
- Benchmark (quick): ~5 minutes
- Benchmark (standard): ~20-30 minutes
- Benchmark (full): ~1 hour
- Report generation: < 1 minute

---

**Total Time**: Frame extraction + benchmark time + ~1 min

For 2×3-min videos + standard benchmark: ~35 minutes total

---

## NEXT: Integration

After benchmarking:
1. Review `benchmark_report.md`
2. Choose best config (model + quantization + batch)
3. Use findings in your main pipeline
4. Configure with optimal parameters

---

**Need help?** See `GETTING_STARTED.md` for detailed guide.
