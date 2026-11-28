"""Planetoid dataset loading, caching, structural statistics, and subgraph extraction."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid

from cora_gnn.config import DATA_DIR, DATASET_CONFIGS

_DATASET_CACHE: dict[tuple[str, str], Data] = {}


def load_planetoid_dataset(name: str = "Cora", root: Path = DATA_DIR) -> tuple[Data, dict[int, str]]:
    """Load and cache a PyTorch Geometric Planetoid dataset split."""
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from {list(DATASET_CONFIGS)}.")

    cache_key = (name, str(Path(root).resolve()))
    if cache_key not in _DATASET_CACHE:
        dataset = Planetoid(root=str(root), name=name)
        _DATASET_CACHE[cache_key] = dataset[0]

    return _DATASET_CACHE[cache_key], DATASET_CONFIGS[name]["classes"]


def get_node_split(data: Data, node_id: int) -> str:
    """Return the benchmark split membership ('train', 'val', 'test', or 'unlabeled') for a node."""
    if bool(data.train_mask[node_id].item()):
        return "train"
    if bool(data.val_mask[node_id].item()):
        return "val"
    if bool(data.test_mask[node_id].item()):
        return "test"
    return "unlabeled"


def compute_graph_statistics(data: Data, dataset_name: str = "Cora") -> dict[str, Any]:
    """Compute structural and homophily statistics for a citation graph."""
    src, dst = data.edge_index[0], data.edge_index[1]
    same_label = (data.y[src] == data.y[dst]).float()
    edge_homophily = float(same_label.mean().item()) if data.num_edges > 0 else 0.0

    degrees = torch.bincount(src, minlength=data.num_nodes).float()
    return {
        "dataset": dataset_name,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.num_edges),
        "num_features": int(data.num_node_features),
        "num_classes": int(DATASET_CONFIGS[dataset_name]["num_classes"]),
        "train_nodes": int(data.train_mask.sum().item()),
        "val_nodes": int(data.val_mask.sum().item()),
        "test_nodes": int(data.test_mask.sum().item()),
        "avg_degree": round(float(degrees.mean().item()), 3),
        "max_degree": int(degrees.max().item()),
        "edge_homophily": round(edge_homophily, 4),
    }


def _build_undirected_adjacency(edge_index: torch.Tensor, num_nodes: int) -> list[set[int]]:
    """Build an undirected adjacency list without self-loops for neighborhood inspection."""
    adj: list[set[int]] = [set() for _ in range(num_nodes)]
    src_list = edge_index[0].tolist()
    dst_list = edge_index[1].tolist()
    for u, v in zip(src_list, dst_list):
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def extract_k_hop_subgraph(
    data: Data,
    node_id: int,
    class_map: dict[int, str],
    num_hops: int = 1,
    max_nodes: int = 25,
) -> dict[str, Any]:
    """Extract a real k-hop citation neighborhood around node_id with ground-truth metadata."""
    if node_id < 0 or node_id >= data.num_nodes:
        raise ValueError(f"node_id {node_id} out of range [0, {data.num_nodes - 1}]")

    adj = _build_undirected_adjacency(data.edge_index, data.num_nodes)

    visited: dict[int, int] = {node_id: 0}
    queue: deque[int] = deque([node_id])
    while queue and len(visited) < max_nodes:
        curr = queue.popleft()
        hop = visited[curr]
        if hop >= num_hops:
            continue
        for nbr in sorted(adj[curr]):
            if nbr not in visited:
                visited[nbr] = hop + 1
                queue.append(nbr)
                if len(visited) >= max_nodes:
                    break

    selected_nodes = sorted(visited.keys(), key=lambda nid: (visited[nid], nid))
    selected_set = set(selected_nodes)

    nodes_payload = []
    for nid in selected_nodes:
        true_id = int(data.y[nid].item())
        nodes_payload.append(
            {
                "node_id": nid,
                "hop": visited[nid],
                "degree": len(adj[nid]),
                "true_class_id": true_id,
                "true_class_name": class_map[true_id],
                "split": get_node_split(data, nid),
            }
        )

    edges_payload = []
    for u in selected_nodes:
        for v in sorted(adj[u]):
            if v in selected_set and u < v:
                edges_payload.append({"source": u, "target": v})

    one_hop_neighbors = sorted(adj[node_id])
    center_label = int(data.y[node_id].item())
    if one_hop_neighbors:
        same_topic = sum(1 for nbr in one_hop_neighbors if int(data.y[nbr].item()) == center_label)
        local_homophily = round(same_topic / len(one_hop_neighbors), 4)
    else:
        local_homophily = None

    return {
        "center_node": node_id,
        "num_hops": num_hops,
        "total_degree": len(one_hop_neighbors),
        "local_homophily": local_homophily,
        "nodes": nodes_payload,
        "edges": edges_payload,
    }
