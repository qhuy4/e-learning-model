import argparse
import json
import os
import statistics
import time
from pathlib import Path

import psutil
import torch

from app.config import settings
from app.main import get_model


def run_benchmark(n_warmup: int, n_requests: int, batch_texts: list):
    model = get_model()
    device_mem_before = None

    if model.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        device_mem_before = torch.cuda.memory_allocated()

    texts = (batch_texts * (n_requests // len(batch_texts) + 1))[
        :n_requests
    ]

    # Warmup
    for t in texts[:n_warmup]:
        model.generate(t)

    latencies = []
    for t in texts:
        t0 = time.perf_counter()
        model.generate(t)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()

    def pct(p):
        if not latencies:
            return 0
        k = (len(latencies) - 1) * p / 100
        f = int(k)
        c = min(f + 1, len(latencies) - 1)
        return latencies[f] + (latencies[c] - latencies[f]) * (k - f)

    process = psutil.Process(os.getpid())
    ram_mb = process.memory_info().rss / (1024 * 1024)

    vram_mb = None
    if model.device == "cuda":
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    model_files = [
        p for p in Path(model.model_path).iterdir()
        if p.is_file() and p.suffix in (".safetensors", ".bin")
    ]
    model_size_mb = sum(p.stat().st_size for p in model_files) / (1024 * 1024)

    results = {
        "model_path": str(model.model_path),
        "device": model.device,
        "model_load_time_s": round(model.load_time_s, 3),
        "n_requests": n_requests,
        "n_warmup": n_warmup,
        "p50_latency_ms": round(pct(50), 2),
        "p95_latency_ms": round(pct(95), 2),
        "p99_latency_ms": round(pct(99), 2),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "min_latency_ms": round(min(latencies), 2),
        "max_latency_ms": round(max(latencies), 2),
        "throughput_rps": round(
            n_requests / (sum(latencies) / 1000), 2
        ),
        "ram_mb": round(ram_mb, 1),
        "vram_mb": round(vram_mb, 1) if vram_mb else None,
        "model_size_mb": round(model_size_mb, 1),
        "num_beams": settings.num_beams,
        "max_input_tokens": settings.max_input_tokens,
        "max_new_tokens": settings.max_new_tokens,
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--out",
        default="grammar/production/benchmark_results.json",
    )
    args = parser.parse_args()

    samples = [
        "She go to school yesterday.",
        "The cat sit on the mat.",
        "I has a apple and he have a banana.",
        "This is a perfectly fine sentence.",
        "He did not knew the answer to the question.",
        "The quick brown fox jumps over the lazy dog.",
        "Wir gehen morgen ins Kino.",
        "Visit https://example.com for more info.",
        "John and Mary was at the store.",
        "i like cats and dogs",
    ]

    results = run_benchmark(args.warmup, args.requests, samples)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
