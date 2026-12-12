"""
benchmark.py
Benchmarks FP32 PyTorch, FP32 ONNX, and INT8 ONNX model variants on both CPU and CUDA GPU
(50 warmup frames + 200 timed inferences using time.perf_counter() and torch.cuda.synchronize()),
plus mAP50 and disk file size, outputting results/benchmark.md.

Formulas & Geometry Overview (plain language):
- Mean Latency (ms/frame) = (Total Elapsed Time / N_iterations) * 1000
- Throughput (FPS) = N_iterations / Total Elapsed Time = 1000 / Mean Latency (ms)
- Proper GPU benchmarking requires calling torch.cuda.synchronize() before starting and after
  finishing the timer so asynchronous CUDA kernel launches are fully accounted for.
"""

import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from ultralytics import YOLO

import config


def _benchmark_pytorch(weights_path: Path, imgsz: int, device_str: str) -> tuple[float, float]:
    """Measure latency (ms) and FPS for PyTorch .pt model on 'cpu' or 'cuda'."""
    model = YOLO(str(weights_path)).model
    model.eval()
    device = torch.device(device_str)
    model.to(device)

    dummy_input = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float32)

    with torch.no_grad():
        for _ in range(config.WARMUP_ITERATIONS):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(config.BENCHMARK_ITERATIONS):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / config.BENCHMARK_ITERATIONS) * 1000.0
    fps = config.BENCHMARK_ITERATIONS / elapsed
    return round(latency_ms, 2), round(fps, 2)


def _benchmark_onnx(onnx_path: Path, imgsz: int, use_cuda: bool) -> Optional[tuple[float, float]]:
    """Measure latency (ms) and FPS for an ONNX model using ONNX Runtime CPU or CUDA provider."""
    available = ort.get_available_providers()
    if use_cuda:
        if "CUDAExecutionProvider" not in available:
            return None
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    except Exception as exc:
        print(f"Skipping ONNX runtime on {'CUDA' if use_cuda else 'CPU'} for {onnx_path.name}: {exc}")
        return None

    input_name = session.get_inputs()[0].name
    dummy_np = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(config.WARMUP_ITERATIONS):
        _ = session.run(None, {input_name: dummy_np})
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(config.BENCHMARK_ITERATIONS):
        _ = session.run(None, {input_name: dummy_np})
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / config.BENCHMARK_ITERATIONS) * 1000.0
    fps = config.BENCHMARK_ITERATIONS / elapsed
    return round(latency_ms, 2), round(fps, 2)


def _evaluate_variant_map50(model_path: Path, imgsz: int) -> Optional[float]:
    """Compute mAP50 on the val split for PyTorch or ONNX models via Ultralytics."""
    try:
        yolo_eval = YOLO(str(model_path), task="detect")
        metrics = yolo_eval.val(
            data=str(config.DATA_YAML_PATH),
            imgsz=imgsz,
            split="val",
            device=config.DEVICE,
            verbose=False,
        )
        return round(float(metrics.box.map50), 4)
    except Exception as exc:
        print(f"WARNING: Could not compute mAP50 for {model_path.name}: {exc}")
        return None


def run_benchmarks(
    pt_path: Path,
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    imgsz: int = 640,
) -> pd.DataFrame:
    """Benchmark all three variants across CPU and GPU and write results/benchmark.md."""
    variants = [
        ("FP32 PyTorch (.pt)", pt_path, "pt"),
        ("FP32 ONNX (.onnx)", fp32_onnx_path, "onnx"),
        ("INT8 ONNX (Quantized)", int8_onnx_path, "onnx"),
    ]

    rows = []
    for label, path, kind in variants:
        if not path.exists():
            print(f"Skipping missing artifact: {path}")
            continue

        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        map50 = _evaluate_variant_map50(path, imgsz=imgsz)

        if kind == "pt":
            cpu_lat, cpu_fps = _benchmark_pytorch(path, imgsz, "cpu")
            gpu_res = _benchmark_pytorch(path, imgsz, "cuda") if torch.cuda.is_available() else None
        else:
            cpu_res = _benchmark_onnx(path, imgsz, use_cuda=False)
            cpu_lat, cpu_fps = cpu_res if cpu_res else (np.nan, np.nan)
            gpu_res = _benchmark_onnx(path, imgsz, use_cuda=True)

        gpu_lat, gpu_fps = gpu_res if gpu_res else (np.nan, np.nan)

        rows.append({
            "Variant": label,
            "File": path.name,
            "imgsz": imgsz,
            "Size (MB)": size_mb,
            "mAP50": map50,
            "CPU Latency (ms)": cpu_lat,
            "CPU FPS": cpu_fps,
            "GPU Latency (ms)": gpu_lat,
            "GPU FPS": gpu_fps,
        })

    df_bench = pd.DataFrame(rows)
    csv_path = config.RESULTS_DIR / "benchmark.csv"
    md_path = config.RESULTS_DIR / "benchmark.md"

    df_bench.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Edge Optimization & FPS Benchmark (Before vs. After Quantization)\n\n")
        f.write(
            f"- **Warmup iterations:** {config.WARMUP_ITERATIONS}\n"
            f"- **Timed iterations:** {config.BENCHMARK_ITERATIONS}\n"
            f"- **GPU Hardware:** {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}\n\n"
        )
        f.write(df_bench.to_markdown(index=False) + "\n")

    print("\n" + "=" * 80)
    print("BEFORE VS. AFTER QUANTIZATION BENCHMARK")
    print("=" * 80)
    print(df_bench.to_markdown(index=False))
    print(f"\nSummary: Saved benchmark comparison to {md_path} and {csv_path}.")
    return df_bench


if __name__ == "__main__":
    pt_files = sorted(config.WEIGHTS_DIR.glob("*_best.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No *_best.pt weights in {config.WEIGHTS_DIR}.")
    pt_file = pt_files[0]
    stem = pt_file.stem.replace("_best", "")
    imgsz = 960 if "img960" in stem else 640
    fp32_onnx = config.WEIGHTS_DIR / f"{stem}_fp32.onnx"
    int8_candidates = list(config.WEIGHTS_DIR.glob(f"{stem}_int8_*.onnx"))
    int8_onnx = int8_candidates[0] if int8_candidates else config.WEIGHTS_DIR / f"{stem}_int8_static.onnx"
    run_benchmarks(pt_file, fp32_onnx, int8_onnx, imgsz=imgsz)