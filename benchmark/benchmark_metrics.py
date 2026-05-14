"""
Benchmark metrics collection for VLM inference.

Measures Time To First Token (TTFT), tokens per second, latency, and token counts.
"""

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class BenchmarkMetrics:
    """Container for benchmark metrics from a single inference."""
    
    model_name: str
    quantization: str
    batch_size: int
    ttft_seconds: float  # Time to first token
    tokens_per_second: float
    total_latency_seconds: float
    tokens_generated: int
    memory_used_mb: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    
    def __str__(self):
        """Human-readable representation of metrics."""
        s = f"Model: {self.model_name}\n"
        s += f"Quantization: {self.quantization}\n"
        s += f"Batch size: {self.batch_size}\n"
        s += f"TTFT: {self.ttft_seconds:.4f}s\n"
        s += f"Tokens/sec: {self.tokens_per_second:.2f}\n"
        s += f"Total latency: {self.total_latency_seconds:.4f}s\n"
        s += f"Tokens generated: {self.tokens_generated}\n"
        
        if self.memory_used_mb:
            s += f"Memory used: {self.memory_used_mb:.1f} MB\n"
        if self.peak_memory_mb:
            s += f"Peak memory: {self.peak_memory_mb:.1f} MB\n"
        
        return s
    
    def to_csv_row(self) -> list:
        """Convert to CSV row format."""
        return [
            self.model_name,
            self.quantization,
            self.batch_size,
            f"{self.ttft_seconds:.6f}",
            f"{self.tokens_per_second:.4f}",
            f"{self.total_latency_seconds:.6f}",
            self.tokens_generated,
            f"{self.memory_used_mb:.1f}" if self.memory_used_mb else "",
            f"{self.peak_memory_mb:.1f}" if self.peak_memory_mb else "",
        ]


def calculate_ttft(start_time: float, first_token_time: float) -> float:
    """
    Calculate Time To First Token in seconds.
    
    Args:
        start_time: Timestamp when generation started
        first_token_time: Timestamp when first token was generated
        
    Returns:
        TTFT in seconds (non-negative)
    """
    return max(first_token_time - start_time, 0.0)


def calculate_tokens_per_second(total_tokens: int, generation_time: float) -> float:
    """
    Calculate tokens generated per second.
    
    Args:
        total_tokens: Number of tokens generated
        generation_time: Time taken for generation (from first token to end)
        
    Returns:
        Tokens per second (non-negative)
    """
    if generation_time <= 0:
        return 0.0
    return total_tokens / generation_time


def calculate_total_latency(start_time: float, end_time: float) -> float:
    """
    Calculate total end-to-end latency in seconds.
    
    Args:
        start_time: Timestamp when inference started
        end_time: Timestamp when inference completed
        
    Returns:
        Total latency in seconds (non-negative)
    """
    return max(end_time - start_time, 0.0)


def get_memory_usage() -> tuple:
    """
    Get current and peak GPU memory usage if available.
    
    Returns:
        Tuple of (current_memory_mb, peak_memory_mb) or (None, None) if not available
    """
    try:
        import torch
        
        if torch.cuda.is_available():
            current = torch.cuda.memory_allocated() / 1024 / 1024
            peak = torch.cuda.max_memory_allocated() / 1024 / 1024
            return current, peak
    except Exception as e:
        print(f"[WARNING] Could not retrieve GPU memory: {e}")
    
    return None, None


def create_metrics(
    model_name: str,
    quantization: str,
    batch_size: int,
    start_time: float,
    first_token_time: float,
    end_time: float,
    tokens_generated: int,
) -> BenchmarkMetrics:
    """
    Create a BenchmarkMetrics object from timing and token data.
    
    Args:
        model_name: Name of the model tested
        quantization: Quantization mode (fp16, int8, 4bit)
        batch_size: Number of images in the batch
        start_time: Inference start timestamp
        first_token_time: First token generation timestamp
        end_time: Inference end timestamp
        tokens_generated: Total tokens generated
        
    Returns:
        Populated BenchmarkMetrics instance
    """
    ttft = calculate_ttft(start_time, first_token_time)
    total_latency = calculate_total_latency(start_time, end_time)
    generation_time = max(end_time - first_token_time, 1e-9)
    tokens_per_sec = calculate_tokens_per_second(tokens_generated, generation_time)
    
    memory_used, peak_memory = get_memory_usage()
    
    return BenchmarkMetrics(
        model_name=model_name,
        quantization=quantization,
        batch_size=batch_size,
        ttft_seconds=ttft,
        tokens_per_second=tokens_per_sec,
        total_latency_seconds=total_latency,
        tokens_generated=tokens_generated,
        memory_used_mb=memory_used,
        peak_memory_mb=peak_memory,
    )
