"""
VLM processor for segment-based benchmarking.

Loads Qwen VLM models with configurable quantization and runs per-image
inference while measuring TTFT, throughput, latency, and GPU memory.
"""

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, TextIteratorStreamer


class SegmentVLMProcessor:
    """Load a Qwen VLM once and benchmark it across many frame batches."""

    def __init__(
        self,
        model_name: str,
        quantization: str = "fp16",
        max_tokens: int = 150,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.quantization = quantization
        self.max_tokens = max_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor: Optional[AutoProcessor] = None
        self.model = None
        self._load()

    # ------------------------------------------------------------------ #
    # Model loading                                                        #
    # ------------------------------------------------------------------ #

    def _load(self) -> None:
        kwargs: Dict = {"trust_remote_code": True}

        if self.quantization == "fp16":
            kwargs["dtype"] = torch.float16 if self.device == "cuda" else torch.float32

        elif self.quantization == "int8":
            if self.device == "cuda":
                kwargs["load_in_8bit"] = True
            else:
                print("[WARN] int8 quantization requires CUDA — falling back to float32")
                kwargs["dtype"] = torch.float32

        elif self.quantization == "4bit":
            if self.device == "cuda":
                kwargs["load_in_4bit"] = True
                kwargs["bnb_4bit_compute_dtype"] = torch.float16
                kwargs["bnb_4bit_use_double_quant"] = True
            else:
                print("[WARN] 4-bit quantization requires CUDA — falling back to float32")
                kwargs["dtype"] = torch.float32

        kwargs["device_map"] = "auto" if self.device == "cuda" else {"": "cpu"}

        print(f"  Loading processor …")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, trust_remote_code=True
        )

        print(f"  Loading model ({self.quantization}) …")
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name, **kwargs
        )
        self.model.eval()
        print("  Model ready.")

    # ------------------------------------------------------------------ #
    # Single-image inference with streaming TTFT                          #
    # ------------------------------------------------------------------ #

    def _infer_one(self, image: Image.Image, prompt: str) -> Dict:
        """
        Run inference on one image and return timing + token data.
        TextIteratorStreamer only supports batch-size 1, so we process
        images individually regardless of the batch_size setting.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": image},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt"
        ).to(self.model.device)

        streamer = TextIteratorStreamer(
            self.processor.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        result: Dict = {}

        def _gen():
            with torch.no_grad():
                result["out"] = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    streamer=streamer,
                    do_sample=False,
                )

        thread = threading.Thread(target=_gen, daemon=False)
        t_start = time.perf_counter()
        thread.start()

        first_tok_t: Optional[float] = None
        chunks: List[str] = []

        for chunk in streamer:
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            chunks.append(chunk)

        thread.join()
        t_end = time.perf_counter()

        if first_tok_t is None:
            first_tok_t = t_end

        # Use sequence length from model output as the token count
        if "out" in result:
            tokens = int(result["out"].shape[-1])
        else:
            tokens = len(self.processor.tokenizer("".join(chunks)).input_ids)

        return {
            "t_start":    t_start,
            "t_first_tok": first_tok_t,
            "t_end":      t_end,
            "tokens":     tokens,
        }

    # ------------------------------------------------------------------ #
    # Batch processing                                                     #
    # ------------------------------------------------------------------ #

    def process_batch(self, frame_paths: List[str], prompt: str) -> Dict:
        """
        Process a list of frame paths sequentially.

        TTFT is measured from the start of the first image to its first token.
        Throughput (tokens/sec) covers the entire batch from first-token to end.
        Latency covers wall-clock time for the whole batch.

        Returns a dict with all benchmark metrics.
        """
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1024 / 1024
        else:
            mem_before = None

        batch_t0 = time.perf_counter()
        first_tok_abs: Optional[float] = None
        total_tokens = 0

        for path in frame_paths:
            image = Image.open(path).convert("RGB")
            r = self._infer_one(image, prompt)

            if first_tok_abs is None:
                first_tok_abs = r["t_first_tok"]
            total_tokens += r["tokens"]

        batch_t1 = time.perf_counter()

        # Memory after batch
        if torch.cuda.is_available():
            mem_used = torch.cuda.memory_allocated() / 1024 / 1024 - mem_before
            peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
        else:
            mem_used = None
            peak_mem = None

        if first_tok_abs is None:
            first_tok_abs = batch_t1

        ttft          = max(first_tok_abs - batch_t0, 0.0)
        latency       = max(batch_t1 - batch_t0, 0.0)
        gen_time      = max(batch_t1 - first_tok_abs, 1e-9)
        tps           = total_tokens / gen_time

        return {
            "ttft_seconds":          round(ttft, 6),
            "tokens_per_second":     round(tps, 4),
            "total_latency_seconds": round(latency, 6),
            "tokens_generated":      total_tokens,
            "memory_used_mb":        round(mem_used, 1) if mem_used is not None else None,
            "peak_memory_mb":        round(peak_mem, 1) if peak_mem is not None else None,
        }

    # ------------------------------------------------------------------ #
    # Cleanup                                                              #
    # ------------------------------------------------------------------ #

    def cleanup(self) -> None:
        """Free GPU memory after benchmarking this model."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  Memory freed.")
