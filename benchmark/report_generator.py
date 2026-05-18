"""
Report Generator — reads results.csv and produces a markdown report + charts.

Usage (from sample_chunk_generation/):
    python -m benchmark.report_generator
    python -m benchmark.report_generator --results path/to/results.csv
                                          --output  path/to/report.md

Can also be called programmatically:
    from benchmark.report_generator import generate_report
    generate_report(results_csv, output_markdown)
"""

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

logger = logging.getLogger(__name__)

# canonical column names written by benchmark_runner.py
_COL_MODEL   = "model"
_COL_QUANT   = "quantization"
_COL_BATCH   = "batch_size"
_COL_TTFT    = "ttft"
_COL_TPS     = "tokens_per_second"
_COL_LATENCY = "latency"
_COL_TOKENS  = "tokens_generated"
_COL_MEM     = "memory_used_mb"

_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]


# ──────────────────────────────────────────────────────────────────────
# CSV loading
# ──────────────────────────────────────────────────────────────────────

def _load(csv_path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not csv_path.exists():
        logger.error(f"Results file not found: {csv_path}")
        return rows

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            try:
                row = dict(raw)
                row[_COL_BATCH]   = int(row.get(_COL_BATCH, 1))
                row[_COL_TTFT]    = float(row.get(_COL_TTFT, 0))
                row[_COL_TPS]     = float(row.get(_COL_TPS, 0))
                row[_COL_LATENCY] = float(row.get(_COL_LATENCY, 0))
                row[_COL_TOKENS]  = int(row.get(_COL_TOKENS, 0))
                mem = row.get(_COL_MEM, "")
                row[_COL_MEM] = float(mem) if mem else None
            except (ValueError, KeyError):
                continue
            rows.append(row)

    return rows


def _uniq(rows: List[Dict], key: str) -> list:
    seen, out = set(), []
    for r in rows:
        v = r.get(key)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


# ──────────────────────────────────────────────────────────────────────
# Markdown tables
# ──────────────────────────────────────────────────────────────────────

def _table_model_comparison(rows: List[Dict]) -> str:
    """Single-image (batch=1) comparison across all models and quantizations."""
    subset = [r for r in rows if r[_COL_BATCH] == 1]
    if not subset:
        return "_No batch=1 results available._\n"

    models = _uniq(subset, _COL_MODEL)
    quants = _uniq(subset, _COL_QUANT)

    lines = [
        "| Model | Quantization | TTFT (s) | Tokens/s | Latency (s) | Tokens | Memory (MB) |",
        "|-------|--------------|----------|----------|-------------|--------|-------------|",
    ]
    for m in models:
        for q in quants:
            hits = [r for r in subset if r[_COL_MODEL] == m and r[_COL_QUANT] == q]
            if not hits:
                continue
            r = hits[0]
            short = m.split("/")[-1]
            mem = f"{r[_COL_MEM]:.0f}" if r[_COL_MEM] else "—"
            lines.append(
                f"| {short} | {q} "
                f"| {r[_COL_TTFT]:.4f} "
                f"| {r[_COL_TPS]:.2f} "
                f"| {r[_COL_LATENCY]:.4f} "
                f"| {r[_COL_TOKENS]} "
                f"| {mem} |"
            )
    return "\n".join(lines) + "\n"


def _table_batch_impact(rows: List[Dict]) -> str:
    """Effect of batch size using fp16 quantization."""
    subset = [r for r in rows if r[_COL_QUANT] == "fp16"]
    if not subset:
        return "_No fp16 results available._\n"

    models = _uniq(subset, _COL_MODEL)
    batches = sorted(_uniq(subset, _COL_BATCH))

    lines = [
        "| Model | Batch | TTFT (s) | Tokens/s | Latency (s) |",
        "|-------|-------|----------|----------|-------------|",
    ]
    for m in models:
        for b in batches:
            hits = [r for r in subset if r[_COL_MODEL] == m and r[_COL_BATCH] == b]
            if not hits:
                continue
            r = hits[0]
            short = m.split("/")[-1]
            lines.append(
                f"| {short} | {b} "
                f"| {r[_COL_TTFT]:.4f} "
                f"| {r[_COL_TPS]:.2f} "
                f"| {r[_COL_LATENCY]:.4f} |"
            )
    return "\n".join(lines) + "\n"


def _table_quant_impact(rows: List[Dict]) -> str:
    """Effect of quantization at a fixed batch size (4 preferred, else first available)."""
    batches = sorted(_uniq(rows, _COL_BATCH))
    target  = 4 if 4 in batches else (batches[0] if batches else 1)
    subset  = [r for r in rows if r[_COL_BATCH] == target]
    if not subset:
        return f"_No results for batch={target}._\n"

    models = _uniq(subset, _COL_MODEL)
    quants = _uniq(subset, _COL_QUANT)

    lines = [
        f"| Model | Quantization | TTFT (s) | Tokens/s | Latency (s) | Memory (MB) |",
        "|-------|--------------|----------|----------|-------------|-------------|",
    ]
    for m in models:
        for q in quants:
            hits = [r for r in subset if r[_COL_MODEL] == m and r[_COL_QUANT] == q]
            if not hits:
                continue
            r = hits[0]
            short = m.split("/")[-1]
            mem = f"{r[_COL_MEM]:.0f}" if r[_COL_MEM] else "—"
            lines.append(
                f"| {short} | {q} "
                f"| {r[_COL_TTFT]:.4f} "
                f"| {r[_COL_TPS]:.2f} "
                f"| {r[_COL_LATENCY]:.4f} "
                f"| {mem} |"
            )
    return "\n".join(lines) + "\n"


def _summary(rows: List[Dict]) -> str:
    if not rows:
        return ""
    best_ttft    = min(rows, key=lambda r: r[_COL_TTFT])
    best_tps     = max(rows, key=lambda r: r[_COL_TPS])
    best_latency = min(rows, key=lambda r: r[_COL_LATENCY])

    def _fmt(r: Dict) -> str:
        return (
            f"`{r[_COL_MODEL].split('/')[-1]}` / "
            f"`{r[_COL_QUANT]}` / "
            f"batch={r[_COL_BATCH]}"
        )

    lines = [
        "## Key Findings\n",
        f"- **Fastest TTFT**: {_fmt(best_ttft)} → **{best_ttft[_COL_TTFT]:.4f} s**",
        f"- **Best throughput**: {_fmt(best_tps)} → **{best_tps[_COL_TPS]:.2f} tok/s**",
        f"- **Lowest latency**: {_fmt(best_latency)} → **{best_latency[_COL_LATENCY]:.4f} s**",
    ]
    return "\n".join(lines) + "\n"


# ──────────────────────────────────────────────────────────────────────
# Charts
# ──────────────────────────────────────────────────────────────────────

def _bar_chart(
    rows: List[Dict],
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
    filter_batch: Optional[int] = 1,
) -> None:
    if not _HAS_MPL:
        return

    subset = [r for r in rows if filter_batch is None or r[_COL_BATCH] == filter_batch]
    if not subset:
        return

    models = _uniq(subset, _COL_MODEL)
    quants = _uniq(subset, _COL_QUANT)

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 3), 5))
    bar_w = 0.8 / max(len(quants), 1)

    for qi, q in enumerate(quants):
        values, labels = [], []
        for m in models:
            hits = [r for r in subset if r[_COL_MODEL] == m and r[_COL_QUANT] == q]
            if hits:
                values.append(hits[0][metric_col])
                labels.append(m.split("/")[-1])

        if not values:
            continue

        xs = [i + qi * bar_w for i in range(len(values))]
        ax.bar(xs, values, bar_w, label=q.upper(), color=_COLORS[qi % len(_COLORS)])

    ax.set_xticks([i + bar_w * (len(quants) - 1) / 2 for i in range(len(models))])
    ax.set_xticklabels([m.split("/")[-1] for m in models], rotation=15, ha="right")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info(f"Chart saved: {out_path}")


def _chart_ttft(rows: List[Dict], out_dir: Path) -> None:
    _bar_chart(
        rows, _COL_TTFT,
        ylabel="Time To First Token (s)",
        title="TTFT Comparison — batch=1",
        out_path=out_dir / "chart_ttft.png",
        filter_batch=1,
    )


def _chart_throughput(rows: List[Dict], out_dir: Path) -> None:
    batches = sorted(_uniq(rows, _COL_BATCH))
    target  = 4 if 4 in batches else (batches[0] if batches else 1)
    _bar_chart(
        rows, _COL_TPS,
        ylabel="Tokens per Second",
        title=f"Throughput Comparison — batch={target}",
        out_path=out_dir / "chart_throughput.png",
        filter_batch=target,
    )


def _chart_latency(rows: List[Dict], out_dir: Path) -> None:
    batches = sorted(_uniq(rows, _COL_BATCH))
    target  = 4 if 4 in batches else (batches[0] if batches else 1)
    _bar_chart(
        rows, _COL_LATENCY,
        ylabel="Total Latency (s)",
        title=f"Latency Comparison — batch={target}",
        out_path=out_dir / "chart_latency.png",
        filter_batch=target,
    )


# ──────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────

def generate_report(results_csv: Path, output_markdown: Path) -> bool:
    """
    Read *results_csv* and write a markdown report + charts to the
    same directory as *output_markdown*.

    Returns True on success, False if no data was found.
    """
    results_csv     = Path(results_csv)
    output_markdown = Path(output_markdown)

    rows = _load(results_csv)
    if not rows:
        logger.error("No results found — nothing to report.")
        return False

    logger.info(f"Loaded {len(rows)} result(s) from {results_csv}")

    models  = _uniq(rows, _COL_MODEL)
    quants  = _uniq(rows, _COL_QUANT)
    batches = sorted(_uniq(rows, _COL_BATCH))
    ts      = rows[0].get("timestamp", "unknown")

    parts = [
        "# VLM Benchmark Report\n\n",
        "## Configuration\n",
        f"- **Generated** : {ts}\n",
        f"- **Results file** : `{results_csv}`\n",
        f"- **Total runs** : {len(rows)}\n\n",
        "## Models Tested\n",
        *[f"- `{m}`\n" for m in models],
        "\n",
        "## Quantization Modes\n",
        *[f"- `{q}`\n" for q in quants],
        "\n",
        "## Batch Sizes\n",
        *[f"- {b}\n" for b in batches],
        "\n",
        "## Results\n\n",
        "### Single-Image Comparison (batch=1)\n",
        _table_model_comparison(rows),
        "\n",
        "### Batch-Size Impact (fp16)\n",
        _table_batch_impact(rows),
        "\n",
        "### Quantization Impact\n",
        _table_quant_impact(rows),
        "\n",
        _summary(rows),
    ]

    out_dir = output_markdown.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    output_markdown.write_text("".join(parts), encoding="utf-8")
    logger.info(f"Report saved: {output_markdown}")

    if _HAS_MPL:
        logger.info("Generating charts …")
        _chart_ttft(rows, out_dir)
        _chart_throughput(rows, out_dir)
        _chart_latency(rows, out_dir)
    else:
        logger.warning("matplotlib not installed — skipping charts")

    return True


# ──────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────

def _default_results() -> Path:
    """Default results path: benchmark_results/results.csv next to this package."""
    return Path(__file__).parent.parent / "benchmark_results" / "results.csv"


def _default_output() -> Path:
    return Path(__file__).parent.parent / "benchmark_results" / "benchmark_report.md"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Generate VLM benchmark report")
    parser.add_argument(
        "--results",
        default=str(_default_results()),
        help="Path to results CSV (default: benchmark_results/results.csv)",
    )
    parser.add_argument(
        "--output",
        default=str(_default_output()),
        help="Path to output markdown (default: benchmark_results/benchmark_report.md)",
    )
    args = parser.parse_args()

    ok = generate_report(Path(args.results), Path(args.output))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
