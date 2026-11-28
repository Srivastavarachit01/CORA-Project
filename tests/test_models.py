"""Tests for neural models, ONNX export, and numerical parity."""

from pathlib import Path

import torch

from cora_gnn.export_onnx import export_model_to_onnx
from cora_gnn.models import build_model


def test_all_architectures_forward_shapes():
    num_nodes, in_dim, out_dim = 12, 16, 7
    x = torch.randn(num_nodes, in_dim)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

    for arch in ("mlp", "gcn", "gat", "sage"):
        model = build_model(arch, input_dim=in_dim, output_dim=out_dim)
        model.eval()
        logits = model(x, edge_index)
        assert logits.shape == (num_nodes, out_dim)


def test_gcn_onnx_export_and_parity(tmp_path: Path):
    x = torch.randn(20, 32)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
    model = build_model("gcn", input_dim=32, output_dim=7, hidden_dim=16)

    onnx_path = tmp_path / "test_gcn.onnx"
    info = export_model_to_onnx(model, x, edge_index, onnx_path)

    assert onnx_path.exists()
    assert not Path(f"{onnx_path}.data").exists()
    assert info["max_abs_diff"] < 1e-4
    assert info["prediction_agreement"] == 1.0
