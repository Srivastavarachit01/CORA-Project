"""End-to-end API tests for FastAPI endpoints and validation."""

from fastapi.testclient import TestClient

from cora_gnn.api import app

client = TestClient(app)


def test_health_and_info():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    info = client.get("/info")
    assert info.status_code == 200
    body = info.json()
    assert body["model_name"] == "SimpleGCN"
    assert body["feature_dimension"] == 1433
    assert body["num_classes"] == 7
    assert body["graph_stats"]["num_nodes"] == 2708


def test_predict_cora_node_returns_ground_truth_and_real_subgraph():
    res = client.post("/predict/cora_node", json={"node_indices": [0], "include_subgraph": True})
    assert res.status_code == 200
    body = res.json()
    pred = body["predictions"][0]
    assert pred["node_index"] == 0
    assert len(pred["probabilities"]) == 7
    assert abs(sum(pred["probabilities"]) - 1.0) < 1e-4
    assert "true_class_name" in pred
    assert "split" in pred
    assert "subgraph" in body
    assert body["subgraph"]["center_node"] == 0
    assert body["subgraph"]["total_degree"] >= 1


def test_get_cora_subgraph_endpoint():
    res = client.get("/graph/cora/42?hops=1&max_nodes=15")
    assert res.status_code == 200
    body = res.json()
    assert body["center_node"] == 42
    assert len(body["nodes"]) <= 15


def test_predict_custom_graph_and_validation():
    good_payload = {
        "node_features": [[0.0] * 1433, [1.0] * 1433],
        "edge_indices": [[0, 1], [1, 0]],
    }
    res = client.post("/predict", json=good_payload)
    assert res.status_code == 200
    assert len(res.json()["predictions"]) == 2

    bad_feature_len = {"node_features": [[0.0] * 10]}
    assert client.post("/predict", json=bad_feature_len).status_code == 422

    bad_edge_bounds = {
        "node_features": [[0.0] * 1433],
        "edge_indices": [[0], [5]],
    }
    assert client.post("/predict", json=bad_edge_bounds).status_code == 422


def test_benchmark_endpoint():
    res = client.post("/benchmark", json={"runs": 3, "warmup": 1})
    assert res.status_code == 200
    body = res.json()
    assert body["num_nodes"] == 2708
    assert body["onnx_runtime_cpu"]["mean_ms"] > 0
