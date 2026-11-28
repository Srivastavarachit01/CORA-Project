"""Tests for Cora dataset loading, structural statistics, and k-hop subgraph extraction."""

from cora_gnn.datasets import (
    compute_graph_statistics,
    extract_k_hop_subgraph,
    load_planetoid_dataset,
)


def test_cora_loading_and_stats():
    data, class_map = load_planetoid_dataset("Cora")
    stats = compute_graph_statistics(data, "Cora")

    assert stats["num_nodes"] == 2708
    assert stats["num_edges"] == 10556
    assert stats["num_features"] == 1433
    assert stats["num_classes"] == 7
    assert len(class_map) == 7
    assert 0.75 < stats["edge_homophily"] < 0.90


def test_real_subgraph_extraction():
    data, class_map = load_planetoid_dataset("Cora")
    sg = extract_k_hop_subgraph(data, node_id=0, class_map=class_map, num_hops=1, max_nodes=25)

    assert sg["center_node"] == 0
    assert sg["total_degree"] >= 1
    assert sg["nodes"][0]["node_id"] == 0
    assert sg["nodes"][0]["hop"] == 0
    assert len(sg["nodes"]) == sg["total_degree"] + 1
    assert len(sg["edges"]) >= sg["total_degree"]
