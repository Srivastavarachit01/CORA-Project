"""Neural graph and feature-only architectures with a unified forward interface."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLPNet(nn.Module):
    """Two-layer MLP baseline using node features only (ignores graph edges)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 7,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


class SimpleGCN(nn.Module):
    """Two-layer Graph Convolutional Network (Kipf & Welling, 2017)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 7,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GATNet(nn.Module):
    """Two-layer Graph Attention Network (Velickovic et al., 2018)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 8,
        output_dim: int = 7,
        heads: int = 8,
        dropout: float = 0.6,
    ) -> None:
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, output_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GraphSAGENet(nn.Module):
    """Two-layer GraphSAGE network with mean aggregation (Hamilton et al., 2017)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 7,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


ARCHITECTURE_DEFAULTS: dict[str, dict[str, float | int]] = {
    "mlp": {"hidden_dim": 64, "dropout": 0.5},
    "gcn": {"hidden_dim": 64, "dropout": 0.5},
    "gat": {"hidden_dim": 8, "heads": 8, "dropout": 0.6},
    "sage": {"hidden_dim": 64, "dropout": 0.5},
}


def build_model(
    arch: str,
    input_dim: int,
    output_dim: int,
    hidden_dim: int | None = None,
    dropout: float | None = None,
) -> nn.Module:
    """Instantiate a model by architecture key ('mlp', 'gcn', 'gat', 'sage')."""
    key = arch.lower()
    if key not in ARCHITECTURE_DEFAULTS:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {list(ARCHITECTURE_DEFAULTS)}.")

    defaults = ARCHITECTURE_DEFAULTS[key]
    h_dim = int(hidden_dim if hidden_dim is not None else defaults["hidden_dim"])
    drop = float(dropout if dropout is not None else defaults["dropout"])

    if key == "mlp":
        return MLPNet(input_dim=input_dim, hidden_dim=h_dim, output_dim=output_dim, dropout=drop)
    if key == "gcn":
        return SimpleGCN(input_dim=input_dim, hidden_dim=h_dim, output_dim=output_dim, dropout=drop)
    if key == "gat":
        heads = int(defaults["heads"])
        return GATNet(input_dim=input_dim, hidden_dim=h_dim, output_dim=output_dim, heads=heads, dropout=drop)
    return GraphSAGENet(input_dim=input_dim, hidden_dim=h_dim, output_dim=output_dim, dropout=drop)
