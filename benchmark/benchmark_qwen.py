import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, TextIteratorStreamer

from metrics import calculate_total_latency, calculate_tokens_per_second, calculate_ttft

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
RESULTS_CSV = BASE_DIR / "results.csv"
IMAGE_DIR = BASE_DIR / "test_images"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_images(image_dir: Path):
    image_paths = sorted(
        [p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    )
    images = []

    for path in image_paths:
        try:
            image = Image.open(path).convert("RGB")
            images.append((path, image))
        except Exception as exc:
            print(f"[WARNING] Skipping image {path}: {exc}")

    return images


def ensure_results_file():
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "timestamp",
            "model_name",
            "quantization",
            "batch_size",
            "ttft_seconds",
            "tokens_per_second",
            "total_latency_seconds",
            "generated_tokens",
        ])


def append_result(row):
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(row)


def prepare_inputs(processor, images, prompt, device):
    # Build one message per image using the chat template (required by Qwen2-VL)
    all_texts = []
    all_images = []

    for img in images:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": img},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        all_texts.append(text)
        all_images.append(img)

    inputs = processor(
        text=all_texts,
        images=all_images,
        return_tensors="pt",
        padding=True,
    )

    return inputs.to(device)


def load_model(model_name: str, quantization: str, device: str):
    load_kwargs = {
        "trust_remote_code": True,
    }

    if quantization == "fp16":
        if device == "cpu":
            print("[WARN] FP16 is not supported on CPU; using float32 instead.")
            load_kwargs["torch_dtype"] = torch.float32
        else:
            load_kwargs["torch_dtype"] = torch.float16
    elif quantization == "int8":
        load_kwargs["load_in_8bit"] = True
    elif quantization == "4bit":
        load_kwargs["load_in_4bit"] = True
        load_kwargs["bnb_4bit_compute_dtype"] = torch.float16
        load_kwargs["bnb_4bit_use_double_quant"] = True

    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = {"": "cpu"}

    print(f"[MODEL] Loading {model_name} ({quantization})")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kwargs)
    model.eval()

    return processor, model


def run_single_image(model, processor, image, prompt, max_new_tokens, device):
    """Run inference on a single image using streaming to capture TTFT."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "image": image},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(
        processor.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_result = {}

    def generate_thread():
        generation_result["sequences"] = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            streamer=streamer,
            do_sample=False,
        )

    thread = threading.Thread(target=generate_thread)
    start_time = time.perf_counter()
    thread.start()

    first_token_time = None
    generated_chunks = []

    for chunk in streamer:
        if first_token_time is None:
            first_token_time = time.perf_counter()
        generated_chunks.append(chunk)

    thread.join()
    end_time = time.perf_counter()

    generated_text = "".join(generated_chunks).strip()

    if "sequences" in generation_result:
        generated_tokens = generation_result["sequences"].shape[-1]
    else:
        generated_tokens = len(processor.tokenizer(generated_text).input_ids)

    if first_token_time is None:
        first_token_time = end_time

    return {
        "start": start_time,
        "first_token": first_token_time,
        "end": end_time,
        "tokens": generated_tokens,
        "text": generated_text,
    }


def run_generation(model, processor, images, prompt, max_new_tokens):
    device = next(model.parameters()).device

    batch_start = time.perf_counter()
    first_token_time = None
    total_tokens = 0

    for img in images:
        r = run_single_image(model, processor, img, prompt, max_new_tokens, device)
        if first_token_time is None:
            first_token_time = r["first_token"]
        total_tokens += r["tokens"]

    batch_end = time.perf_counter()

    if first_token_time is None:
        first_token_time = batch_end

    total_latency = calculate_total_latency(batch_start, batch_end)
    ttft = calculate_ttft(batch_start, first_token_time)
    generation_time = max(batch_end - first_token_time, 1e-9)
    tokens_per_second = calculate_tokens_per_second(total_tokens, generation_time)

    return {
        "ttft_seconds": round(ttft, 6),
        "total_latency_seconds": round(total_latency, 6),
        "tokens_per_second": round(tokens_per_second, 6),
        "generated_tokens": int(total_tokens),
        "generated_text": "",
    }


def repeat_images(images, batch_size):
    if len(images) >= batch_size:
        return [img for _, img in images[:batch_size]]

    repeated = [img for _, img in images]
    while len(repeated) < batch_size:
        repeated.extend([img for _, img in images])
    return repeated[:batch_size]


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_benchmark():
    config = load_config()
    models = config.get("models", [])
    quantizations = config.get("quantizations", [])
    batch_sizes = config.get("batch_sizes", [])
    max_new_tokens = config.get("max_new_tokens", 100)
    prompt = config.get("prompt", "Describe what is happening in this image in detail.")

    images = load_images(IMAGE_DIR)
    if not images:
        raise FileNotFoundError(
            f"No images found in {IMAGE_DIR}. Add JPG/PNG images to benchmark/test_images/."
        )

    ensure_results_file()
    device = get_device()
    print(f"[SETUP] Device: {device}")
    print(f"[SETUP] Found {len(images)} images for benchmarking.")

    for model_name in models:
        for quantization in quantizations:
            print(f"\nTesting model: {model_name}")
            print(f"Quantization: {quantization}")

            processor, model = load_model(model_name, quantization, device)

            for batch_size in batch_sizes:
                print(f"Batch size: {batch_size}")

                batch_images = repeat_images(images, batch_size)
                result = run_generation(model, processor, batch_images, prompt, max_new_tokens)

                print(f"TTFT: {result['ttft_seconds']}s")
                print(f"Tokens/sec: {result['tokens_per_second']}")
                print(f"Total latency: {result['total_latency_seconds']}s")

                append_result([
                    datetime.utcnow().isoformat(),
                    model_name,
                    quantization,
                    batch_size,
                    result["ttft_seconds"],
                    result["tokens_per_second"],
                    result["total_latency_seconds"],
                    result["generated_tokens"],
                ])

            del model
            torch.cuda.empty_cache()

    print("\n[COMPLETE] Benchmarking finished. Results saved to benchmark/results.csv")


if __name__ == "__main__":
    run_benchmark()
