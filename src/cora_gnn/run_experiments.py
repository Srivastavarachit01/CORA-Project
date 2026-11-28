"""CLI experiment runner for multi-dataset GNN benchmarks, ablations, and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from cora_gnn.baselines import evaluate_rf_ablation
from cora_gnn.benchmark import benchmark_pytorch_vs_onnx
from cora_gnn.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DATASET_CONFIGS,
    DEFAULT_ONNX_PATH,
    DEFAULT_RESULTS_PATH,
    DEFAULT_SEEDS,
)
from cora_gnn.datasets import compute_graph_statistics, load_planetoid_dataset
from cora_gnn.export_onnx import export_model_to_onnx
from cora_gnn.train import run_multi_seed_experiment


def run_all_experiments(
    datasets: list[str],
    seeds: list[int],
    results_path: Path = DEFAULT_RESULTS_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
) -> dict[str, Any]:
    """Run multi-seed GNN & baseline experiments across datasets and benchmark ONNX export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "seeds": seeds,
        "datasets": {},
        "onnx_export": {},
        "inference_benchmark": {},
    }

    best_cora_gcn: torch.nn.Module | None = None
    cora_data = None

    for ds_name in datasets:
        print(f"[{ds_name}] Loading dataset...", flush=True)
        data, _ = load_planetoid_dataset(ds_name, root=DATA_DIR)
        num_classes = DATASET_CONFIGS[ds_name]["num_classes"]
        stats = compute_graph_statistics(data, ds_name)

        runs_summary: list[dict[str, Any]] = []

        # Tabular and graph-structure-only Random Forest ablations
        for rf_mode in ("features", "structure", "combined"):
            res = evaluate_rf_ablation(data, mode=rf_mode, seeds=seeds)
            runs_summary.append(res)
            print(f"  {res['model']}: acc={res['test_accuracy_mean']:.4f}±{res['test_accuracy_std']:.4f}", flush=True)

        # Neural baselines & message-passing architectures
        neural_configs = [
            ("mlp", "full"),
            ("gcn", "no_edges"),
            ("gcn", "constant_features"),
            ("gcn", "full"),
            ("gat", "full"),
            ("sage", "full"),
        ]

        for arch, ablation in neural_configs:
            summary, best_model = run_multi_seed_experiment(
                data=data,
                arch=arch,
                num_classes=num_classes,
                seeds=seeds,
                ablation=ablation,
            )
            runs_summary.append(summary)
            print(f"  {summary['model']}: acc={summary['test_accuracy_mean']:.4f}±{summary['test_accuracy_std']:.4f}", flush=True)
            if ds_name == "Cora" and arch == "gcn" and ablation == "full":
                best_cora_gcn = best_model
                cora_data = data

        report["datasets"][ds_name] = {
            "stats": stats,
            "models": runs_summary,
        }

    if best_cora_gcn is not None and cora_data is not None:
        pt_ckpt = ARTIFACTS_DIR / "simple_gcn_cora.pt"
        torch.save(best_cora_gcn.state_dict(), pt_ckpt)
        export_info = export_model_to_onnx(
            best_cora_gcn,
            cora_data.x,
            cora_data.edge_index,
            onnx_path,
        )
        bench_info = benchmark_pytorch_vs_onnx(
            best_cora_gcn,
            onnx_path,
            cora_data.x,
            cora_data.edge_index,
            warmup=5,
            runs=30,
        )
        report["onnx_export"] = export_info
        report["inference_benchmark"] = bench_info

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Planetoid GNN ablations and ONNX benchmarks.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Cora", "CiteSeer", "PubMed"],
        choices=list(DATASET_CONFIGS.keys()),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )
    args = parser.parse_args()
    report = run_all_experiments(datasets=args.datasets, seeds=args.seeds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
