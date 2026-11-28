"""ONNX export and numerical parity verification for PyTorch graph models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch


def export_model_to_onnx(
    model: torch.nn.Module,
    sample_x: torch.Tensor,
    sample_edge_index: torch.Tensor,
    output_path: Path,
    opset_version: int = 18,
) -> dict[str, Any]:
    """Export a PyTorch graph model to a single self-contained ONNX file and verify parity."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    external_data_path = Path(f"{output_path}.data")
    if external_data_path.exists():
        external_data_path.unlink()

    model.eval()
    torch.onnx.export(
        model,
        (sample_x, sample_edge_index),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["node_features", "edge_indices"],
        output_names=["logits"],
        dynamic_axes={
            "node_features": {0: "num_nodes"},
            "edge_indices": {1: "num_edges"},
        },
        dynamo=False,
    )

    # Inline any external tensor data so the .onnx artifact is portable as a single file.
    if external_data_path.exists():
        proto = onnx.load(str(output_path), load_external_data=True)
        onnx.save_model(proto, str(output_path), save_as_external_data=False)
        external_data_path.unlink()

    return verify_onnx_parity(model, output_path, sample_x, sample_edge_index)


@torch.no_grad()
def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    x: torch.Tensor,
    edge_index: torch.Tensor,
) -> dict[str, Any]:
    """Check numerical equivalence between PyTorch eager execution and ONNX Runtime."""
    model.eval()
    torch_logits = model(x, edge_index).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(
        ["logits"],
        {
            "node_features": x.cpu().numpy().astype(np.float32),
            "edge_indices": edge_index.cpu().numpy().astype(np.int64),
        },
    )[0]

    abs_diff = np.abs(torch_logits - onnx_logits)
    pred_agreement = float(np.mean(torch_logits.argmax(axis=-1) == onnx_logits.argmax(axis=-1)))

    return {
        "onnx_path": str(onnx_path),
        "file_size_kb": round(Path(onnx_path).stat().st_size / 1024.0, 2),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "prediction_agreement": round(pred_agreement, 6),
    }
