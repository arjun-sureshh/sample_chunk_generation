# VLM Benchmark Report

## Benchmark Configuration
- **Results file**: results.csv
- **Generated**: 2026-05-18T04:37:57.282854
- **Total tests**: 2

## Models Tested
- Qwen/Qwen2-VL-2B-Instruct

## Quantization Modes
- FP16

## Batch Sizes Tested
- 1 image(s)
- 4 image(s)

## Results
### Model Comparison (Single Image)
| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) | Tokens |
|-------|--------------|----------|------------|-------------|--------|
| Qwen2-VL-2B-Instruct | fp16 | 24.2317 | 46.79 | 41.6067 | 0 |

### Batch Size Impact (FP16)
| Model | Batch Size | TTFT (s) | Tokens/sec | Latency (s) |
|-------|------------|----------|------------|-------------|
| Qwen2-VL-2B-Instruct | 1 | 24.2317 | 46.79 | 41.6067 |
| Qwen2-VL-2B-Instruct | 4 | 26.8374 | 22.00 | 174.6638 |

### Quantization Impact
| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) |
|-------|--------------|----------|------------|-------------|
| Qwen2-VL-2B-Instruct | fp16 | 26.8374 | 22.00 | 174.6638 |

## Key Findings
**Fastest TTFT**: Qwen2-VL-2B-Instruct (fp16, batch=1) → 24.2317s
**Best Throughput**: Qwen2-VL-2B-Instruct (fp16, batch=1) → 46.79 tokens/sec
**Fastest Total Latency**: Qwen2-VL-2B-Instruct (fp16, batch=1) → 41.6067s

