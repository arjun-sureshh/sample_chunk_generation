"""Benchmarking metric helpers for Qwen VLM inference."""

def calculate_ttft(start_time: float, first_token_time: float) -> float:
    """Time to first token in seconds."""
    return max(first_token_time - start_time, 0.0)


def calculate_tokens_per_second(total_tokens: int, generation_time: float) -> float:
    """Tokens per second during generation."""
    if generation_time <= 0:
        return 0.0
    return total_tokens / generation_time


def calculate_total_latency(start_time: float, end_time: float) -> float:
    """Total request latency in seconds."""
    return max(end_time - start_time, 0.0)
