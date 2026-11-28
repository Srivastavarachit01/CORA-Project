"""FastAPI inference, real subgraph inspection, and benchmark service for Cora GCN."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cora_gnn.benchmark import benchmark_onnx_session, benchmark_pytorch_vs_onnx
from cora_gnn.config import (
    ARTIFACTS_DIR,
    CORA_CLASSES,
    DATA_DIR,
    DEFAULT_ONNX_PATH,
    DEFAULT_RESULTS_PATH,
    LEGACY_ONNX_PATH,
    STATIC_DIR,
)
from cora_gnn.datasets import (
    compute_graph_statistics,
    extract_k_hop_subgraph,
    get_node_split,
    load_planetoid_dataset,
)
from cora_gnn.models import SimpleGCN


class GraphPredictRequest(BaseModel):
    node_features: List[List[float]]
    edge_indices: Optional[List[List[int]]] = None


class CoraNodeRequest(BaseModel):
    node_indices: List[int] = Field(..., min_length=1)
    include_subgraph: bool = True


class BenchmarkRequest(BaseModel):
    runs: int = Field(default=15, ge=3, le=100)
    warmup: int = Field(default=3, ge=1, le=20)


def resolve_onnx_path() -> Path:
    """Locate the exported ONNX model artifact, preferring artifacts/."""
    if DEFAULT_ONNX_PATH.exists():
        return DEFAULT_ONNX_PATH
    if LEGACY_ONNX_PATH.exists():
        return LEGACY_ONNX_PATH
    raise FileNotFoundError(
        f"ONNX model not found at {DEFAULT_ONNX_PATH} or {LEGACY_ONNX_PATH}"
    )


@lru_cache(maxsize=1)
def get_onnx_session() -> tuple[ort.InferenceSession, Path]:
    """Create and cache an optimized CPU ONNX Runtime InferenceSession."""
    model_path = resolve_onnx_path()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return session, model_path


@lru_cache(maxsize=1)
def get_cora_bundle():
    """Load and cache Cora graph data, class map, and summary statistics."""
    data, class_map = load_planetoid_dataset("Cora", root=DATA_DIR)
    stats = compute_graph_statistics(data, "Cora")
    return data, class_map, stats


@lru_cache(maxsize=1)
def get_pytorch_cora_model() -> Optional[SimpleGCN]:
    """Load the trained PyTorch SimpleGCN checkpoint if available for live A/B benchmarking."""
    ckpt_path = ARTIFACTS_DIR / "simple_gcn_cora.pt"
    if not ckpt_path.exists():
        return None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hidden_dim = int(state["conv1.bias"].shape[0])
    model = SimpleGCN(input_dim=1433, hidden_dim=hidden_dim, output_dim=7)
    model.load_state_dict(state)
    model.eval()
    return model


def softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=-1, keepdims=True)


def run_onnx_inference(
    node_features: np.ndarray,
    edge_index: np.ndarray,
    node_indices_to_return: list[int],
) -> tuple[dict[str, Any], np.ndarray]:
    """Execute ONNX Runtime inference and format per-node predictions."""
    session, _ = get_onnx_session()
    logits = session.run(
        ["logits"],
        {
            "node_features": node_features.astype(np.float32),
            "edge_indices": edge_index.astype(np.int64),
        },
    )[0]
    probabilities = softmax(logits)
    predicted_classes = logits.argmax(axis=-1)

    results = []
    for idx in node_indices_to_return:
        pred_id = int(predicted_classes[idx])
        results.append(
            {
                "node_index": idx,
                "predicted_class_id": pred_id,
                "predicted_class_name": CORA_CLASSES[pred_id],
                "probabilities": probabilities[idx].tolist(),
                "logits": logits[idx].tolist(),
            }
        )

    payload = {
        "num_nodes": int(node_features.shape[0]),
        "num_edges": int(edge_index.shape[1]),
        "predictions": results,
    }
    return payload, predicted_classes


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    application = FastAPI(
        title="Cora Citation Network GNN & ONNX Inference API",
        version="0.2.0",
        description="Graph Neural Network node classification, real citation subgraph inspection, and ONNX vs PyTorch benchmarking.",
    )

    @application.get("/")
    def home_page():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"service": "Cora GCN ONNX API", "status": "running"}

    @application.get("/health")
    def health_check():
        session, model_path = get_onnx_session()
        return {
            "status": "healthy",
            "providers": session.get_providers(),
            "model_file": model_path.name,
        }

    @application.get("/info")
    def model_info():
        session, model_path = get_onnx_session()
        _, _, stats = get_cora_bundle()
        return {
            "model_name": "SimpleGCN",
            "model_file": model_path.name,
            "file_size_kb": round(model_path.stat().st_size / 1024.0, 2),
            "providers": session.get_providers(),
            "feature_dimension": 1433,
            "num_classes": 7,
            "class_mapping": CORA_CLASSES,
            "graph_stats": stats,
            "inputs": [
                {"name": inp.name, "shape": inp.shape, "type": inp.type}
                for inp in session.get_inputs()
            ],
            "outputs": [
                {"name": out.name, "shape": out.shape, "type": out.type}
                for out in session.get_outputs()
            ],
        }

    @application.post("/predict")
    def predict_custom_graph(request: GraphPredictRequest):
        if not request.node_features:
            raise HTTPException(400, "node_features cannot be empty")

        for idx, feature_vector in enumerate(request.node_features):
            if len(feature_vector) != 1433:
                raise HTTPException(
                    422,
                    f"Node {idx} has {len(feature_vector)} features; expected exactly 1433.",
                )

        node_features = np.asarray(request.node_features, dtype=np.float32)
        num_nodes = node_features.shape[0]

        if request.edge_indices is not None and len(request.edge_indices) > 0:
            edge_index = np.asarray(request.edge_indices, dtype=np.int64)
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise HTTPException(422, "edge_indices must have shape [2, num_edges]")
            if edge_index.shape[1] > 0 and (
                edge_index.min() < 0 or edge_index.max() >= num_nodes
            ):
                raise HTTPException(
                    422,
                    f"edge_indices entries must be within [0, {num_nodes - 1}]",
                )
        else:
            node_ids = np.arange(num_nodes, dtype=np.int64)
            edge_index = np.vstack([node_ids, node_ids])

        payload, _ = run_onnx_inference(node_features, edge_index, list(range(num_nodes)))
        return payload

    @application.post("/predict/cora_node")
    def predict_real_cora_nodes(request: CoraNodeRequest):
        data, class_map, _ = get_cora_bundle()
        max_idx = data.num_nodes - 1
        invalid = [i for i in request.node_indices if i < 0 or i > max_idx]
        if invalid:
            raise HTTPException(
                400,
                f"node_indices out of range (must be 0 to {max_idx}): {invalid}",
            )

        payload, predicted_classes = run_onnx_inference(
            data.x.numpy(),
            data.edge_index.numpy(),
            request.node_indices,
        )

        src_nodes = data.edge_index[0].numpy()
        degrees = np.bincount(src_nodes, minlength=data.num_nodes)

        for pred in payload["predictions"]:
            nid = pred["node_index"]
            true_id = int(data.y[nid].item())
            pred["true_class_id"] = true_id
            pred["true_class_name"] = class_map[true_id]
            pred["is_correct"] = pred["predicted_class_id"] == true_id
            pred["split"] = get_node_split(data, nid)
            pred["degree"] = int(degrees[nid])

        if request.include_subgraph and len(request.node_indices) == 1:
            subgraph = extract_k_hop_subgraph(
                data,
                request.node_indices[0],
                class_map,
                num_hops=1,
                max_nodes=25,
            )
            for node in subgraph["nodes"]:
                pid = int(predicted_classes[node["node_id"]])
                node["predicted_class_id"] = pid
                node["predicted_class_name"] = class_map[pid]
            payload["subgraph"] = subgraph

        return payload

    @application.get("/graph/cora/{node_id}")
    def get_cora_subgraph(
        node_id: int,
        hops: int = Query(default=1, ge=1, le=2),
        max_nodes: int = Query(default=25, ge=5, le=60),
    ):
        data, class_map, _ = get_cora_bundle()
        if node_id < 0 or node_id >= data.num_nodes:
            raise HTTPException(400, f"node_id must be between 0 and {data.num_nodes - 1}")

        subgraph = extract_k_hop_subgraph(
            data,
            node_id=node_id,
            class_map=class_map,
            num_hops=hops,
            max_nodes=max_nodes,
        )
        _, predicted_classes = run_onnx_inference(
            data.x.numpy(),
            data.edge_index.numpy(),
            [node_id],
        )
        for node in subgraph["nodes"]:
            pid = int(predicted_classes[node["node_id"]])
            node["predicted_class_id"] = pid
            node["predicted_class_name"] = class_map[pid]
            node["is_correct"] = pid == node["true_class_id"]

        return subgraph

    @application.get("/experiments")
    def get_experiment_results():
        if not DEFAULT_RESULTS_PATH.exists():
            raise HTTPException(
                404,
                "Experiment results not generated yet. Run `python -m cora_gnn.run_experiments`.",
            )
        with open(DEFAULT_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    @application.post("/benchmark")
    def run_live_benchmark(request: BenchmarkRequest = BenchmarkRequest()):
        data, _, _ = get_cora_bundle()
        session, model_path = get_onnx_session()
        pt_model = get_pytorch_cora_model()

        if pt_model is not None:
            return benchmark_pytorch_vs_onnx(
                pt_model,
                model_path,
                data.x,
                data.edge_index,
                warmup=request.warmup,
                runs=request.runs,
            )

        ort_summary = benchmark_onnx_session(
            session,
            data.x.numpy(),
            data.edge_index.numpy(),
            warmup=request.warmup,
            runs=request.runs,
        )
        return {
            "num_nodes": int(data.num_nodes),
            "num_edges": int(data.num_edges),
            "onnx_runtime_cpu": ort_summary,
            "onnx_file_size_kb": round(model_path.stat().st_size / 1024.0, 2),
        }

    if STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


app = create_app()
