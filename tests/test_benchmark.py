"""Tests for PyTorch vs ONNX Runtime benchmarking utility."""

from pathlib import Path

import torch

from cora_gnn.benchmark import benchmark_pytorch_vs_onnx
from cora_gnn.export_onnx import export_model_to_onnx
from cora_gnn.models import build_model


def test_benchmark_pytorch_vs_onnx(tmp_path: Path):
    x = torch.randn(30, 16)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    model = build_model("gcn", input_dim=16, output_dim=7, hidden_dim=8)
    onnx_path = tmp_path / "bench_gcn.onnx"
    export_model_to_onnx(model, x, edge_index, onnx_path)

    report = benchmark_pytorch_vs_onnx(model, onnx_path, x, edge_index, warmup=1, runs=3)
    assert report["num_nodes"] == 30
    assert report["pytorch_cpu"]["mean_ms"] > 0
    assert report["onnx_runtime_cpu"]["mean_ms"] > 0
    assert report["max_abs_logit_diff"] < 1e-4
