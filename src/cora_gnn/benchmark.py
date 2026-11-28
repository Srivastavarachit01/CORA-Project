"""Latency and throughput benchmarking for PyTorch eager vs ONNX Runtime inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch


def _summarize_latencies(latencies_ms: list[float], num_nodes: int) -> dict[str, float]:
    """Compute summary latency percentiles and node throughput."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "throughput_nodes_per_sec": round((num_nodes / mean_ms) * 1000.0, 1) if mean_ms > 0 else 0.0,
    }


def benchmark_onnx_session(
    session: ort.InferenceSession,
    x_np: np.ndarray,
    edge_np: np.ndarray,
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, Any]:
    """Benchmark an ONNX Runtime InferenceSession on fixed inputs."""
    feeds = {
        "node_features": x_np.astype(np.float32),
        "edge_indices": edge_np.astype(np.int64),
    }
    for _ in range(warmup):
        session.run(["logits"], feeds)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(["logits"], feeds)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    summary = _summarize_latencies(latencies_ms, num_nodes=x_np.shape[0])
    summary["runs"] = runs
    summary["warmup"] = warmup
    summary["providers"] = session.get_providers()
    return summary


@torch.no_grad()
def benchmark_pytorch_vs_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, Any]:
    """Compare PyTorch CPU eager inference against ONNX Runtime CPUExecutionProvider."""
    model.eval()
    x_cpu = x.cpu()
    edge_cpu = edge_index.cpu()

    for _ in range(warmup):
        _ = model(x_cpu, edge_cpu)

    pt_latencies: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        pt_out = model(x_cpu, edge_cpu)
        pt_latencies.append((time.perf_counter() - t0) * 1000.0)

    pt_summary = _summarize_latencies(pt_latencies, num_nodes=x_cpu.shape[0])
    pt_summary["runs"] = runs
    pt_summary["warmup"] = warmup

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    x_np = x_cpu.numpy().astype(np.float32)
    edge_np = edge_cpu.numpy().astype(np.int64)
    ort_summary = benchmark_onnx_session(session, x_np, edge_np, warmup=warmup, runs=runs)

    ort_out = session.run(["logits"], {"node_features": x_np, "edge_indices": edge_np})[0]
    max_diff = float(np.abs(pt_out.numpy() - ort_out).max())

    speedup = round(pt_summary["mean_ms"] / ort_summary["mean_ms"], 2) if ort_summary["mean_ms"] > 0 else 0.0

    return {
        "num_nodes": int(x_cpu.shape[0]),
        "num_edges": int(edge_cpu.shape[1]),
        "pytorch_cpu": pt_summary,
        "onnx_runtime_cpu": ort_summary,
        "speedup_onnx_over_pytorch": speedup,
        "max_abs_logit_diff": max_diff,
        "onnx_file_size_kb": round(Path(onnx_path).stat().st_size / 1024.0, 2),
    }
