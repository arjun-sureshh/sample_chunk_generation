"""
Report Generator

Reads results.csv and generates comprehensive markdown report with tables and charts.

Usage:
    python report_generator.py --results ./benchmark_results/results.csv --output ./benchmark_results/report.md
"""

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

logger = logging.getLogger(__name__)


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )


def load_results_csv(csv_path: Path) -> List[Dict]:
    """
    Load results from CSV file.
    
    Args:
        csv_path: Path to results CSV
        
    Returns:
        List of result dictionaries
    """
    results = []
    
    if not csv_path.exists():
        logger.error(f"Results file not found: {csv_path}")
        return results
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric strings to numbers
            try:
                row["batch_size"] = int(row.get("batch_size", 1))
                row["ttft_seconds"] = float(row.get("ttft_seconds", 0))
                row["tokens_per_second"] = float(row.get("tokens_per_second", 0))
                row["total_latency_seconds"] = float(row.get("total_latency_seconds", 0))
                row["tokens_generated"] = int(row.get("tokens_generated", 0))
                
                if row.get("memory_used_mb"):
                    row["memory_used_mb"] = float(row["memory_used_mb"])
                if row.get("peak_memory_mb"):
                    row["peak_memory_mb"] = float(row["peak_memory_mb"])
            except ValueError as e:
                logger.warning(f"Could not parse row: {e}")
                continue
            
            results.append(row)
    
    return results


def get_unique_values(results: List[Dict], key: str):
    """Get unique values for a key, sorted."""
    return sorted(set(r.get(key) for r in results if r.get(key)))


def create_model_comparison_table(results: List[Dict]) -> str:
    """Create table comparing models at batch size 1."""
    models = get_unique_values(results, "model_name")
    quantizations = get_unique_values(results, "quantization")
    
    # Filter for batch_size = 1
    filtered = [r for r in results if r.get("batch_size") == 1]
    
    if not filtered:
        return "No single-image benchmark results available.\n"
    
    lines = [
        "| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) | Tokens |",
        "|-------|--------------|----------|------------|-------------|--------|",
    ]
    
    for model in models:
        for quant in quantizations:
            row_data = [
                r for r in filtered
                if r.get("model_name") == model and r.get("quantization") == quant
            ]
            
            if row_data:
                r = row_data[0]
                model_short = model.split("/")[-1]
                lines.append(
                    f"| {model_short} | {quant} | "
                    f"{r['ttft_seconds']:.4f} | {r['tokens_per_second']:.2f} | "
                    f"{r['total_latency_seconds']:.4f} | {r['tokens_generated']} |"
                )
    
    return "\n".join(lines) + "\n"


def create_batch_size_table(results: List[Dict]) -> str:
    """Create table showing impact of batch size."""
    models = get_unique_values(results, "model_name")
    batch_sizes = get_unique_values(results, "batch_size")
    
    # Use FP16 for comparison
    filtered = [
        r for r in results if r.get("quantization") == "fp16"
    ]
    
    if not filtered:
        return "No FP16 results available.\n"
    
    lines = [
        "| Model | Batch Size | TTFT (s) | Tokens/sec | Latency (s) |",
        "|-------|------------|----------|------------|-------------|",
    ]
    
    for model in models:
        for batch in batch_sizes:
            row_data = [
                r for r in filtered
                if r.get("model_name") == model and r.get("batch_size") == batch
            ]
            
            if row_data:
                r = row_data[0]
                model_short = model.split("/")[-1]
                lines.append(
                    f"| {model_short} | {batch} | "
                    f"{r['ttft_seconds']:.4f} | {r['tokens_per_second']:.2f} | "
                    f"{r['total_latency_seconds']:.4f} |"
                )
    
    return "\n".join(lines) + "\n"


def create_quantization_table(results: List[Dict]) -> str:
    """Create table showing impact of quantization."""
    models = get_unique_values(results, "model_name")
    quantizations = get_unique_values(results, "quantization")
    batch_sizes = get_unique_values(results, "batch_size")
    
    # Use batch_size = 4 if available, else first available
    target_batch = 4 if 4 in batch_sizes else (batch_sizes[0] if batch_sizes else 1)
    
    filtered = [r for r in results if r.get("batch_size") == target_batch]
    
    if not filtered:
        return f"No results for batch size {target_batch}.\n"
    
    lines = [
        f"| Model | Quantization | TTFT (s) | Tokens/sec | Latency (s) |",
        "|-------|--------------|----------|------------|-------------|",
    ]
    
    for model in models:
        for quant in quantizations:
            row_data = [
                r for r in filtered
                if r.get("model_name") == model and r.get("quantization") == quant
            ]
            
            if row_data:
                r = row_data[0]
                model_short = model.split("/")[-1]
                lines.append(
                    f"| {model_short} | {quant} | "
                    f"{r['ttft_seconds']:.4f} | {r['tokens_per_second']:.2f} | "
                    f"{r['total_latency_seconds']:.4f} |"
                )
    
    return "\n".join(lines) + "\n"


def generate_ttft_chart(results: List[Dict], output_path: Path):
    """Generate TTFT comparison chart."""
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available; skipping chart generation")
        return
    
    models = get_unique_values(results, "model_name")
    quantizations = get_unique_values(results, "quantization")
    
    # Filter for batch_size = 1
    filtered = [r for r in results if r.get("batch_size") == 1]
    
    if not filtered:
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bar_width = 0.25
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1"]
    
    for i, quant in enumerate(quantizations):
        ttfts = []
        labels = []
        
        for model in models:
            row_data = [
                r for r in filtered
                if r.get("model_name") == model and r.get("quantization") == quant
            ]
            
            if row_data:
                ttfts.append(row_data[0]["ttft_seconds"])
                if i == 0:
                    labels.append(model.split("/")[-1])
        
        if ttfts:
            positions = [x + (bar_width * i) for x in range(len(ttfts))]
            ax.bar(positions, ttfts, bar_width, label=quant.upper(), color=colors[i % len(colors)])
    
    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("TTFT (seconds)", fontsize=12, fontweight="bold")
    ax.set_title("Time To First Token Comparison (Batch Size 1)", fontsize=14, fontweight="bold")
    ax.set_xticks([x + bar_width for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    logger.info(f"Chart saved: {output_path}")


def generate_throughput_chart(results: List[Dict], output_path: Path):
    """Generate tokens/sec comparison chart."""
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available; skipping chart generation")
        return
    
    models = get_unique_values(results, "model_name")
    quantizations = get_unique_values(results, "quantization")
    batch_sizes = get_unique_values(results, "batch_size")
    
    # Use batch_size = 4 if available
    target_batch = 4 if 4 in batch_sizes else (batch_sizes[0] if batch_sizes else 1)
    
    filtered = [r for r in results if r.get("batch_size") == target_batch]
    
    if not filtered:
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bar_width = 0.25
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1"]
    
    for i, quant in enumerate(quantizations):
        tps_list = []
        labels = []
        
        for model in models:
            row_data = [
                r for r in filtered
                if r.get("model_name") == model and r.get("quantization") == quant
            ]
            
            if row_data:
                tps_list.append(row_data[0]["tokens_per_second"])
                if i == 0:
                    labels.append(model.split("/")[-1])
        
        if tps_list:
            positions = [x + (bar_width * i) for x in range(len(tps_list))]
            ax.bar(positions, tps_list, bar_width, label=quant.upper(), color=colors[i % len(colors)])
    
    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Tokens Per Second", fontsize=12, fontweight="bold")
    ax.set_title(f"Generation Speed Comparison (Batch Size {target_batch})", fontsize=14, fontweight="bold")
    ax.set_xticks([x + bar_width for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    logger.info(f"Chart saved: {output_path}")


def summarize_findings(results: List[Dict]) -> str:
    """Generate summary of key findings."""
    if not results:
        return "No results available for analysis.\n"
    
    # Find best in each metric
    fastest_ttft = min(results, key=lambda r: r.get("ttft_seconds", float('inf')))
    fastest_tps = max(results, key=lambda r: r.get("tokens_per_second", 0))
    fastest_latency = min(results, key=lambda r: r.get("total_latency_seconds", float('inf')))
    
    summary = []
    summary.append("## Key Findings\n")
    
    model_ttft = fastest_ttft.get("model_name", "Unknown").split("/")[-1]
    summary.append(
        f"**Fastest TTFT**: {model_ttft} "
        f"({fastest_ttft.get('quantization')}, batch={fastest_ttft.get('batch_size')}) "
        f"→ {fastest_ttft.get('ttft_seconds', 0):.4f}s\n"
    )
    
    model_tps = fastest_tps.get("model_name", "Unknown").split("/")[-1]
    summary.append(
        f"**Best Throughput**: {model_tps} "
        f"({fastest_tps.get('quantization')}, batch={fastest_tps.get('batch_size')}) "
        f"→ {fastest_tps.get('tokens_per_second', 0):.2f} tokens/sec\n"
    )
    
    model_latency = fastest_latency.get("model_name", "Unknown").split("/")[-1]
    summary.append(
        f"**Fastest Total Latency**: {model_latency} "
        f"({fastest_latency.get('quantization')}, batch={fastest_latency.get('batch_size')}) "
        f"→ {fastest_latency.get('total_latency_seconds', 0):.4f}s\n"
    )
    
    return "".join(summary)


def generate_report(results_csv: Path, output_markdown: Path):
    """
    Generate comprehensive benchmark report.
    
    Args:
        results_csv: Path to input results CSV
        output_markdown: Path to output markdown report
    """
    logger.info(f"Loading results from {results_csv}...")
    results = load_results_csv(results_csv)
    
    if not results:
        logger.error("No results found!")
        return False
    
    logger.info(f"Found {len(results)} benchmark results")
    
    # Build report
    report_lines = []
    
    report_lines.append("# VLM Benchmark Report\n\n")
    
    report_lines.append("## Benchmark Configuration\n")
    report_lines.append(f"- **Results file**: {results_csv}\n")
    report_lines.append(f"- **Generated**: {results[0].get('timestamp', 'Unknown')}\n")
    report_lines.append(f"- **Total tests**: {len(results)}\n\n")
    
    # Models tested
    models = get_unique_values(results, "model_name")
    report_lines.append("## Models Tested\n")
    for model in models:
        report_lines.append(f"- {model}\n")
    report_lines.append("\n")
    
    # Quantizations tested
    quantizations = get_unique_values(results, "quantization")
    report_lines.append("## Quantization Modes\n")
    for quant in quantizations:
        report_lines.append(f"- {quant.upper()}\n")
    report_lines.append("\n")
    
    # Batch sizes tested
    batch_sizes = get_unique_values(results, "batch_size")
    report_lines.append("## Batch Sizes Tested\n")
    for batch in batch_sizes:
        report_lines.append(f"- {batch} image(s)\n")
    report_lines.append("\n")
    
    # Results tables
    report_lines.append("## Results\n")
    report_lines.append("### Model Comparison (Single Image)\n")
    report_lines.append(create_model_comparison_table(results))
    report_lines.append("\n")
    
    report_lines.append("### Batch Size Impact (FP16)\n")
    report_lines.append(create_batch_size_table(results))
    report_lines.append("\n")
    
    report_lines.append("### Quantization Impact\n")
    report_lines.append(create_quantization_table(results))
    report_lines.append("\n")
    
    # Findings
    report_lines.append(summarize_findings(results))
    report_lines.append("\n")
    
    report_content = "".join(report_lines)
    
    # Write markdown report
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    with open(output_markdown, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    logger.info(f"Report saved: {output_markdown}")
    
    # Generate charts
    if MATPLOTLIB_AVAILABLE:
        chart1_path = output_markdown.parent / "chart_ttft.png"
        chart2_path = output_markdown.parent / "chart_throughput.png"
        
        logger.info("Generating charts...")
        generate_ttft_chart(results, chart1_path)
        generate_throughput_chart(results, chart2_path)
    else:
        logger.warning("matplotlib not installed; skipping chart generation")
    
    logger.info("\n✓ Report generation complete!")
    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate VLM benchmark report from results CSV"
    )
    parser.add_argument(
        "--results",
        type=str,
        default="benchmark_results/results.csv",
        help="Path to results CSV file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results/benchmark_report.md",
        help="Path to output markdown report",
    )
    
    args = parser.parse_args()
    
    setup_logging()
    
    results_csv = Path(args.results)
    output_markdown = Path(args.output)
    
    success = generate_report(results_csv, output_markdown)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
