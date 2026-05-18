# VLM Benchmark Report

## Configuration
- **Generated** : 2026-05-18T05:00:00Z
- **Results file** : `/home/user/Desktop/vlm-Benchmark-sample-chunk-generation/sample_chunk_generation/benchmark_results/results.csv`
- **Total runs** : 6

## Models Tested
- `Qwen/Qwen2-VL-2B-Instruct`
- `Qwen/Qwen2.5-VL-7B-Instruct`

## Quantization Modes
- `fp16`

## Batch Sizes
- 1
- 4
- 8

## Results

### Single-Image Comparison (batch=1)
| Model | Quantization | TTFT (s) | Tokens/s | Latency (s) | Tokens | Memory (MB) |
|-------|--------------|----------|----------|-------------|--------|-------------|
| Qwen2-VL-2B-Instruct | fp16 | 25.3000 | 73.90 | 35.8000 | 777 | — |
| Qwen2.5-VL-7B-Instruct | fp16 | 30.5000 | 55.20 | 60.0000 | 900 | — |

### Batch-Size Impact (fp16)
| Model | Batch | TTFT (s) | Tokens/s | Latency (s) |
|-------|-------|----------|----------|-------------|
| Qwen2-VL-2B-Instruct | 1 | 25.3000 | 73.90 | 35.8000 |
| Qwen2-VL-2B-Instruct | 4 | 26.1000 | 22.10 | 174.0000 |
| Qwen2-VL-2B-Instruct | 8 | 27.0000 | 11.50 | 350.0000 |
| Qwen2.5-VL-7B-Instruct | 1 | 30.5000 | 55.20 | 60.0000 |
| Qwen2.5-VL-7B-Instruct | 4 | 31.0000 | 18.30 | 260.0000 |
| Qwen2.5-VL-7B-Instruct | 8 | 32.5000 | 10.10 | 510.0000 |

### Quantization Impact
| Model | Quantization | TTFT (s) | Tokens/s | Latency (s) | Memory (MB) |
|-------|--------------|----------|----------|-------------|-------------|
| Qwen2-VL-2B-Instruct | fp16 | 26.1000 | 22.10 | 174.0000 | — |
| Qwen2.5-VL-7B-Instruct | fp16 | 31.0000 | 18.30 | 260.0000 | — |

## Key Findings

- **Fastest TTFT**: `Qwen2-VL-2B-Instruct` / `fp16` / batch=1 → **25.3000 s**
- **Best throughput**: `Qwen2-VL-2B-Instruct` / `fp16` / batch=1 → **73.90 tok/s**
- **Lowest latency**: `Qwen2-VL-2B-Instruct` / `fp16` / batch=1 → **35.8000 s**
