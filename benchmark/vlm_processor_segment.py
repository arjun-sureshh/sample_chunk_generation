"""
Vision Language Model processor for segment-based inference.

Loads Qwen VLM models with support for different quantization modes
and processes multiple images in a single batch.
"""

import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import yaml
from PIL import Image
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    TextIteratorStreamer,
)


class SegmentVLMProcessor:
    """Processor for segment-based VLM inference with quantization support."""
    
    def __init__(
        self,
        model_name: str,
        quantization: str = "fp16",
        device: Optional[str] = None,
        max_tokens: int = 200,
    ):
        """
        Initialize the VLM processor.
        
        Args:
            model_name: HuggingFace model identifier
            quantization: Quantization mode (fp16, int8, 4bit)
            device: Device to load model on (cuda, cpu, or auto)
            max_tokens: Maximum tokens to generate
        """
        self.model_name = model_name
        self.quantization = quantization
        self.max_tokens = max_tokens
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"[VLM] Initializing {model_name}")
        print(f"[VLM] Quantization: {quantization}")
        print(f"[VLM] Device: {self.device}")
        
        self.processor = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the model with appropriate quantization settings."""
        load_kwargs = {
            "trust_remote_code": True,
        }
        
        # Set quantization parameters
        if self.quantization == "fp16":
            if self.device == "cpu":
                print("[WARN] FP16 not supported on CPU; using float32 instead")
                load_kwargs["torch_dtype"] = torch.float32
            else:
                load_kwargs["torch_dtype"] = torch.float16
        
        elif self.quantization == "int8":
            if self.device != "cpu":
                load_kwargs["load_in_8bit"] = True
            else:
                print("[WARN] INT8 not supported on CPU; using float32 instead")
                load_kwargs["torch_dtype"] = torch.float32
        
        elif self.quantization == "4bit":
            if self.device != "cpu":
                load_kwargs["load_in_4bit"] = True
                load_kwargs["bnb_4bit_compute_dtype"] = torch.float16
                load_kwargs["bnb_4bit_use_double_quant"] = True
            else:
                print("[WARN] 4-bit not supported on CPU; using float32 instead")
                load_kwargs["torch_dtype"] = torch.float32
        
        # Set device mapping
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = {"": "cpu"}
        
        # Load processor
        print(f"[VLM] Loading processor for {self.model_name}...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        
        # Load model
        print(f"[VLM] Loading model {self.model_name}...")
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.model_name,
            **load_kwargs,
        )
        self.model.eval()
        print("[VLM] Model loaded successfully")
    
    def process_segment(
        self,
        frame_paths: List[str],
        prompt: str,
    ) -> Tuple[str, int, float, float, float]:
        """
        Process a segment of images and generate a summary.
        
        Args:
            frame_paths: List of paths to image frames
            prompt: Text prompt for the model
            
        Returns:
            Tuple of (generated_text, tokens_generated, ttft, generation_time, total_time)
        """
        # Load images
        images = []
        for frame_path in frame_paths:
            try:
                img = Image.open(frame_path).convert("RGB")
                images.append(img)
            except Exception as e:
                print(f"[ERROR] Could not load image {frame_path}: {e}")
                raise
        
        if not images:
            raise ValueError("No valid images provided for processing")
        
        # Record timing
        start_time = time.perf_counter()
        
        # Prepare inputs
        texts = [prompt] * len(images)
        inputs = self.processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(self.model.device)
        
        # Set up streamer for TTFT measurement
        streamer = TextIteratorStreamer(
            self.processor.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        
        generation_kwargs = {
            **inputs,
            "max_new_tokens": self.max_tokens,
            "streamer": streamer,
            "do_sample": False,
            "temperature": 0.0,
        }
        
        generation_started = False
        first_token_time = None
        generated_chunks = []
        
        # Run generation in thread
        def generate():
            with torch.no_grad():
                self.model.generate(**generation_kwargs)
        
        thread = threading.Thread(target=generate, daemon=False)
        thread.start()
        
        # Capture tokens and TTFT
        for chunk in streamer:
            if not generation_started:
                first_token_time = time.perf_counter()
                generation_started = True
            generated_chunks.append(chunk)
        
        thread.join()
        end_time = time.perf_counter()
        
        # Prepare results
        generated_text = "".join(generated_chunks).strip()
        
        # Count tokens in generated text
        if generated_text:
            tokenized = self.processor.tokenizer(
                generated_text,
                return_tensors="pt",
                padding=False,
            )
            tokens_generated = tokenized.input_ids.shape[-1]
        else:
            tokens_generated = 0
        
        # Calculate timings
        if first_token_time is None:
            first_token_time = end_time
        
        ttft = max(first_token_time - start_time, 0.0)
        generation_time = max(end_time - first_token_time, 1e-9)
        total_time = max(end_time - start_time, 0.0)
        
        return generated_text, tokens_generated, ttft, generation_time, total_time
    
    def cleanup(self):
        """Clean up model and free memory."""
        if self.model is not None:
            del self.model
        if self.processor is not None:
            del self.processor
        
        torch.cuda.empty_cache()
        print("[VLM] Model cleaned up and memory freed")


def load_processor_config() -> dict:
    """Load configuration from benchmark config file."""
    config_path = Path(__file__).parent / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config
