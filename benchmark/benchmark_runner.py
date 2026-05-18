"""
VLM Benchmark Runner — main orchestrator.

Usage (from sample_chunk_generation/):
    python -m benchmark.benchmark_runner

What it does:
  1. Reads MODELS, QUANTIZATIONS, BATCH_SIZES from pipeline_config.py
  2. Extracts frames automatically if the frames folder is empty
  3. Loops every model × quantization × batch_size combination
  4. Displays live progress: [3/18] Qwen2.5-VL-7B | int8 | batch=4
  5. Writes one CSV row per run to benchmark_results/results.csv
  6. Calls report_generator automatically when all runs are done
"""

import csv
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import torch

# ── package imports ────────────────────────────────────────────────────
from .pipeline_config import (
    ANALYSIS_PROMPT,
    BATCH_SIZES,
    FRAME_EXTRACTION,
    FRAMES_FOLDER,
    MAX_NEW_TOKENS,
    MODELS,
    QUANTIZATIONS,
    RESULTS_FOLDER,
    VIDEO_FOLDER,
)
from .vlm_processor_segment import SegmentVLMProcessor

# ── output paths ───────────────────────────────────────────────────────
RESULTS_CSV = RESULTS_FOLDER / "results.csv"

CSV_HEADER = [
    "timestamp",
    "model",
    "quantization",
    "batch_size",
    "ttft",
    "tokens_per_second",
    "latency",
    "tokens_generated",
    "memory_used_mb",
]


# ──────────────────────────────────────────────────────────────────────
# Frame helpers
# ──────────────────────────────────────────────────────────────────────

def _collect_frames(folder: Path) -> List[Path]:
    """Return a sorted flat list of all image files under *folder*."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    frames: List[Path] = []
    if not folder.exists():
        return frames
    for video_dir in sorted(folder.iterdir()):
        if video_dir.is_dir():
            frames.extend(
                sorted(p for p in video_dir.iterdir() if p.suffix.lower() in exts)
            )
    return frames


def _build_batch(frames: List[Path], batch_size: int) -> List[str]:
    """Return exactly batch_size frame paths, repeating the list if needed."""
    pool = list(frames)
    while len(pool) < batch_size:
        pool.extend(frames)
    return [str(p) for p in pool[:batch_size]]


# ──────────────────────────────────────────────────────────────────────
# CSV helpers
# ──────────────────────────────────────────────────────────────────────

def _init_csv() -> None:
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_HEADER)


def _append_row(row: list) -> None:
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


# ──────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────

def run() -> None:
    _print_header()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    if device == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print()

    # ── ensure frames are available ────────────────────────────────────
    frames = _collect_frames(FRAMES_FOLDER)
    if not frames:
        print(f"No frames found in {FRAMES_FOLDER}.")
        print("Extracting frames from videos …")
        _extract_frames()
        frames = _collect_frames(FRAMES_FOLDER)

    if not frames:
        print(
            f"\nERROR: Still no frames after extraction.\n"
            f"  Add video files to: {VIDEO_FOLDER}\n"
            f"  Then re-run:  python -m benchmark.frame_extractor"
        )
        sys.exit(1)

    print(f"Frames available : {len(frames)}")
    print()

    # ── prepare CSV ────────────────────────────────────────────────────
    _init_csv()

    total = len(MODELS) * len(QUANTIZATIONS) * len(BATCH_SIZES)
    run_idx = 0
    skipped = 0

    # ── main loop ──────────────────────────────────────────────────────
    for model_name in MODELS:
        for quantization in QUANTIZATIONS:
            short = model_name.split("/")[-1]
            print(f"{'─'*60}")
            print(f"Loading  {short}  |  {quantization}")

            try:
                proc = SegmentVLMProcessor(
                    model_name=model_name,
                    quantization=quantization,
                    max_tokens=MAX_NEW_TOKENS,
                )
            except Exception as exc:
                skip_count = len(BATCH_SIZES)
                run_idx   += skip_count
                skipped   += skip_count
                print(f"  [SKIP] Load failed: {exc}")
                continue

            for batch_size in BATCH_SIZES:
                run_idx += 1
                print(
                    f"\n[{run_idx}/{total}]  "
                    f"{short}  |  {quantization}  |  batch={batch_size}"
                )

                batch = _build_batch(frames, batch_size)

                try:
                    result = proc.process_batch(batch, ANALYSIS_PROMPT)
                except Exception as exc:
                    skipped += 1
                    print(f"  [ERROR] Inference failed: {exc}")
                    traceback.print_exc()
                    continue

                _print_result(result)

                _append_row([
                    datetime.now(timezone.utc).isoformat(),
                    model_name,
                    quantization,
                    batch_size,
                    result["ttft_seconds"],
                    result["tokens_per_second"],
                    result["total_latency_seconds"],
                    result["tokens_generated"],
                    result.get("memory_used_mb") or "",
                ])

            proc.cleanup()

    # ── summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Benchmark finished  ({run_idx - skipped}/{total} runs completed)")
    print(f"Results → {RESULTS_CSV}")
    print(f"{'='*60}\n")

    # ── auto-generate report ───────────────────────────────────────────
    try:
        from .report_generator import generate_report
        report_path = RESULTS_FOLDER / "benchmark_report.md"
        generate_report(RESULTS_CSV, report_path)
        print(f"Report  → {report_path}")
    except Exception as exc:
        print(f"[WARN] Report generation failed: {exc}")


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

def _extract_frames() -> None:
    from .frame_extractor import extract_all_videos
    try:
        extract_all_videos(
            video_folder=VIDEO_FOLDER,
            output_folder=FRAMES_FOLDER,
            frames_per_second=FRAME_EXTRACTION["frames_per_second"],
            max_frames=FRAME_EXTRACTION.get("max_frames"),
        )
    except Exception as exc:
        print(f"  [WARN] Frame extraction failed: {exc}")


def _print_result(r: dict) -> None:
    print(f"  TTFT        : {r['ttft_seconds']:.4f} s")
    print(f"  Tokens/sec  : {r['tokens_per_second']:.2f}")
    print(f"  Latency     : {r['total_latency_seconds']:.4f} s")
    print(f"  Tokens      : {r['tokens_generated']}")
    if r.get("memory_used_mb"):
        print(f"  Memory used : {r['memory_used_mb']:.1f} MB")
    if r.get("peak_memory_mb"):
        print(f"  Peak memory : {r['peak_memory_mb']:.1f} MB")


def _print_header() -> None:
    print("=" * 60)
    print("  VLM BENCHMARK PIPELINE")
    print(f"  Models        : {len(MODELS)}")
    print(f"  Quantizations : {QUANTIZATIONS}")
    print(f"  Batch sizes   : {BATCH_SIZES}")
    print(f"  Total runs    : {len(MODELS) * len(QUANTIZATIONS) * len(BATCH_SIZES)}")
    print("=" * 60)
    print()


if __name__ == "__main__":
    run()
