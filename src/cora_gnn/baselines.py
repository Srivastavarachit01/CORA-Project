"""Tabular and graph-structure-only Random Forest baselines for ablation studies."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.data import Data


def compute_structural_features(data: Data) -> np.ndarray:
    """Build label-free sparse graph structural features (degree, neighbor degree, triangles, PageRank)."""
    num_nodes = data.num_nodes
    src = data.edge_index[0].numpy()
    dst = data.edge_index[1].numpy()

    # Remove self-loops and symmetrize into a sparse binary adjacency matrix
    mask = src != dst
    adj = sp.csr_matrix(
        (np.ones(int(mask.sum()), dtype=np.float32), (src[mask], dst[mask])),
        shape=(num_nodes, num_nodes),
    )
    adj = adj.maximum(adj.T).tocsr()
    adj.data[:] = 1.0

    degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    log_degree = np.log1p(degree)

    safe_deg = np.where(degree > 0, degree, 1.0)
    mean_nbr_degree = np.asarray(adj @ degree).ravel() / safe_deg

    # Two-hop walk count and triangle count via sparse matrix products
    adj_sq = adj @ adj
    two_hop_walks = np.asarray(adj_sq.sum(axis=1)).ravel().astype(np.float32)
    # Number of wedges closed at node i equals (A^2 * A)_{ii} / 2 = sum_j (A^2)_{ij} * A_{ij} / 2
    triangles = np.asarray(adj_sq.multiply(adj).sum(axis=1)).ravel() / 2.0
    possible_tri = degree * (degree - 1.0) / 2.0
    clustering = np.divide(
        triangles,
        possible_tri,
        out=np.zeros_like(triangles, dtype=np.float32),
        where=possible_tri > 0,
    )

    # Power-iteration PageRank (damping = 0.85)
    col_sums = np.asarray(adj.sum(axis=0)).ravel()
    inv_col = np.where(col_sums > 0, 1.0 / np.where(col_sums > 0, col_sums, 1.0), 0.0)
    transition = adj @ sp.diags(inv_col, format="csr")
    pr = np.full(num_nodes, 1.0 / num_nodes, dtype=np.float32)
    damping = 0.85
    for _ in range(30):
        pr = (1.0 - damping) / num_nodes + damping * (transition @ pr)

    return np.column_stack(
        [degree, log_degree, mean_nbr_degree, np.log1p(two_hop_walks), clustering, pr]
    ).astype(np.float32)


def evaluate_rf_ablation(
    data: Data,
    mode: str,
    seeds: list[int],
) -> dict:
    """Evaluate Random Forest under 'features', 'structure', or 'combined' feature ablations."""
    if mode not in {"features", "structure", "combined"}:
        raise ValueError("mode must be one of {'features', 'structure', 'combined'}")

    x_tfidf = TfidfTransformer().fit_transform(data.x.numpy()).toarray()
    if mode == "features":
        features = x_tfidf
    elif mode == "structure":
        features = compute_structural_features(data)
    else:
        features = np.hstack([x_tfidf, compute_structural_features(data)])

    y = data.y.numpy()
    train_mask = data.train_mask.numpy()
    test_mask = data.test_mask.numpy()

    x_train, y_train = features[train_mask], y[train_mask]
    x_test, y_test = features[test_mask], y[test_mask]

    accs, f1s = [], []
    for seed in seeds:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(x_train, y_train)
        preds = clf.predict(x_test)
        accs.append(float(accuracy_score(y_test, preds)))
        f1s.append(float(f1_score(y_test, preds, average="macro")))

    return {
        "model": f"rf_{mode}",
        "ablation": mode,
        "seeds": seeds,
        "test_accuracy_mean": round(float(np.mean(accs)), 4),
        "test_accuracy_std": round(float(np.std(accs)), 4),
        "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
        "test_macro_f1_std": round(float(np.std(f1s)), 4),
        "per_seed_accuracy": [round(v, 4) for v in accs],
    }
