"""Reproducible multi-seed training, early stopping, and feature/edge ablation."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data

from cora_gnn.models import build_model


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_ablation_inputs(data: Data, ablation: str = "full") -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare (x, edge_index) tensors according to the requested ablation mode."""
    if ablation == "full":
        return data.x, data.edge_index
    if ablation == "no_edges":
        node_ids = torch.arange(data.num_nodes, dtype=torch.long)
        self_loops = torch.stack([node_ids, node_ids], dim=0)
        return data.x, self_loops
    if ablation == "constant_features":
        ones = torch.ones((data.num_nodes, data.num_node_features), dtype=data.x.dtype)
        return ones, data.edge_index
    raise ValueError(f"Unknown ablation '{ablation}'. Choose from full, no_edges, constant_features.")


@torch.no_grad()
def evaluate_mask(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[float, float, torch.Tensor]:
    """Evaluate accuracy and macro-F1 on a boolean node mask."""
    model.eval()
    logits = model(x, edge_index)
    preds = logits.argmax(dim=-1)
    acc = float((preds[mask] == y[mask]).float().mean().item())
    macro_f1 = float(
        f1_score(y[mask].cpu().numpy(), preds[mask].cpu().numpy(), average="macro")
    )
    return acc, macro_f1, preds


def train_single_run(
    data: Data,
    arch: str = "gcn",
    num_classes: int = 7,
    seed: int = 42,
    hidden_dim: int | None = None,
    dropout: float | None = None,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 200,
    patience: int = 30,
    ablation: str = "full",
) -> dict[str, Any]:
    """Train one model seed with deepcopy early stopping on validation accuracy."""
    set_seed(seed)
    x, edge_index = prepare_ablation_inputs(data, ablation=ablation)
    model = build_model(
        arch=arch,
        input_dim=data.num_node_features,
        output_dim=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        val_acc, _, _ = evaluate_mask(model, x, edge_index, data.y, data.val_mask)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    test_acc, test_f1, _ = evaluate_mask(model, x, edge_index, data.y, data.test_mask)
    return {
        "model": model,
        "seed": seed,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "epochs_run": epochs_run,
    }


def run_multi_seed_experiment(
    data: Data,
    arch: str,
    num_classes: int,
    seeds: list[int],
    hidden_dim: int | None = None,
    dropout: float | None = None,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 200,
    patience: int = 30,
    ablation: str = "full",
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Run multiple seeds and return aggregated mean ± std metrics plus the best-val model."""
    runs = []
    best_overall_val = -1.0
    best_model: torch.nn.Module | None = None

    for seed in seeds:
        result = train_single_run(
            data=data,
            arch=arch,
            num_classes=num_classes,
            seed=seed,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            ablation=ablation,
        )
        runs.append(result)
        if result["best_val_accuracy"] > best_overall_val:
            best_overall_val = result["best_val_accuracy"]
            best_model = result["model"]

    accs = [r["test_accuracy"] for r in runs]
    f1s = [r["test_macro_f1"] for r in runs]
    vals = [r["best_val_accuracy"] for r in runs]

    summary = {
        "model": f"{arch}_{ablation}" if ablation != "full" else arch,
        "arch": arch,
        "ablation": ablation,
        "seeds": seeds,
        "val_accuracy_mean": round(float(np.mean(vals)), 4),
        "test_accuracy_mean": round(float(np.mean(accs)), 4),
        "test_accuracy_std": round(float(np.std(accs)), 4),
        "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "test_macro_f1_std": round(float(np.std(f1s)), 4),
        "per_seed_accuracy": accs,
    }
    assert best_model is not None
    return summary, best_model
