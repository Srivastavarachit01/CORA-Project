# Citation Network GNN Research & ONNX Inference Systems

**Author:** Rachit Srivastava ([`Srivastavarachit01`](https://github.com/Srivastavarachit01)) · `rachitsrivastava1845@gmail.com`  
**Repository:** [https://github.com/Srivastavarachit01/CORA-Project](https://github.com/Srivastavarachit01/CORA-Project)

A reproducible Graph Neural Network research and ML systems project evaluating message-passing architectures and feature/topology ablations across **Cora**, **CiteSeer**, and **PubMed**, paired with a containerized **ONNX Runtime + FastAPI** inference service, real citation-subgraph inspection UI, and live PyTorch vs. ONNX Runtime latency profiling.

---

## Key Contributions

1. **Controlled Research Ablations Across 3 Planetoid Benchmarks (`Cora`, `CiteSeer`, `PubMed`)**
   - Multi-seed evaluation (`5` seeds: `42, 123, 256, 512, 1024`) reporting **Mean ± Std** Test Accuracy and Macro-F1.
   - Isolates the contribution of node text features vs. graph topology via `rf_features`, `rf_structure` (sparse degree, neighbor-degree, clustering coefficient, PageRank), `rf_combined`, `mlp`, `gcn_no_edges`, `gcn_constant_features`, `gcn`, `gat`, and `sage`.
   - Uses `copy.deepcopy(model.state_dict())` for early stopping to avoid PyTorch parameter aliasing bugs.

2. **ML Systems Benchmarking & Portable ONNX Deployment**
   - Exports the trained 2-layer `SimpleGCN` (`hidden_dim=64`, `weight_decay=5e-4`) to a self-contained single-file ONNX artifact ([`artifacts/simple_gcn_cora.onnx`](artifacts/simple_gcn_cora.onnx), `378.66 KB`, Opset 18) with verified numerical parity (`max_abs_diff = 1.91e-6`, `100%` prediction agreement).
   - Profiles PyTorch CPU eager execution against ONNX Runtime (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) with warmup, `p50`/`p95` latencies, node throughput, and honest characterization of sparse scatter/gather overhead on small graphs.

3. **Real-Graph Inference API, Web UI & Streamlit Explorer**
   - Caches the Cora graph in memory on startup instead of reloading `Planetoid` per request.
   - Returns **real 1-hop/2-hop citation subgraphs** (`GET /graph/cora/{node_id}` and `POST /predict/cora_node`), ground-truth labels, split membership (`train`/`val`/`test`), node degree, and local neighborhood homophily.
   - Includes a live `/benchmark` endpoint, `/experiments` endpoint, Dockerfile, and `pytest` suite covering models, datasets, ONNX parity, and FastAPI routes.

---

## Empirical Results (5 Seeds, Mean ± Std)

### Dataset Topology & Edge Homophily

| Dataset  | Nodes  | Directed Edges | Features | Classes | Train / Val / Test | Avg Degree | Edge Homophily |
|----------|-------:|---------------:|---------:|--------:|-------------------:|-----------:|---------------:|
| Cora     |  2,708 |         10,556 |    1,433 |       7 |   140 / 500 / 1000 |      3.898 |         0.8100 |
| CiteSeer |  3,327 |          9,104 |    3,703 |       6 |   120 / 500 / 1000 |      2.736 |         0.7355 |
| PubMed   | 19,717 |         88,648 |      500 |       3 |    60 / 500 / 1000 |      4.496 |         0.8024 |

### Architecture & Ablation Test Accuracy

| Model / Ablation       | Signal Used       | Cora (Acc)      | CiteSeer (Acc)  | PubMed (Acc)    |
|------------------------|-------------------|-----------------|-----------------|-----------------|
| `rf_structure`         | Graph topology    | 20.78% ± 0.35%  | 22.74% ± 0.48%  | 38.50% ± 0.57%  |
| `gcn_constant_features`| Graph topology    | 31.90% ± 0.00%  | 18.10% ± 0.00%  | 41.32% ± 1.56%  |
| `rf_features`          | TF-IDF features   | 58.36% ± 0.39%  | 58.22% ± 1.48%  | 71.46% ± 1.47%  |
| `rf_combined`          | TF-IDF + topology | 58.06% ± 0.33%  | 58.78% ± 0.81%  | 71.16% ± 1.07%  |
| `mlp`                  | Features only     | 57.38% ± 0.99%  | 53.56% ± 0.59%  | 71.94% ± 0.90%  |
| `gcn_no_edges`         | Features (self)   | 56.56% ± 0.77%  | 53.28% ± 0.64%  | 72.00% ± 0.50%  |
| **`gcn`**              | **Msg Passing**   | **81.26% ± 0.67%** | **68.48% ± 0.66%** | **79.08% ± 0.49%** |
| `gat`                  | Attention         | 80.48% ± 1.95%  | 66.56% ± 2.60%  | 77.00% ± 0.68%  |
| `sage`                 | Mean Aggr         | 79.38% ± 0.75%  | 67.70% ± 1.29%  | 76.74% ± 0.57%  |

**Takeaway:** Neither citation topology alone (`rf_structure`, `gcn_constant_features`) nor paper text features alone (`mlp`, `gcn_no_edges`, `rf_features`) suffices. Combining sparse bag-of-words features with normalized message passing (`gcn`) yields a **+23.88 percentage point** gain over `mlp` on Cora (`81.26%` vs. `57.38%`), **+14.92 pp** on CiteSeer, and **+7.14 pp** on PubMed.

---

## Systems Benchmark: PyTorch CPU vs. ONNX Runtime (Full Cora Graph)

Measured on the full Cora citation graph (`2,708` nodes, `10,556` edges) over `5` warmup + `30` timed iterations:

| Runtime                        | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (nodes/s) | Artifact Size |
|--------------------------------|----------:|---------:|---------:|---------------------:|--------------:|
| PyTorch CPU (eager)            |     4.071 |    4.086 |    4.703 |              665,146 | —             |
| ONNX Runtime (`CPUExecutionProvider`) | 6.724 |    6.393 |    8.507 |              402,724 | 378.66 KB     |

- **Numerical Parity:** `max_abs_diff = 1.91e-6`, `mean_abs_diff = 8.38e-8`, `prediction_agreement = 100.0%`.
- **Systems Finding:** On small graphs (`2,708` nodes), PyTorch eager execution (`4.07 ms`) outperforms ONNX Runtime CPU (`6.72 ms`) because `GCNConv` lowers to sparse `Gather` / `ScatterElements` ops that incur higher ONNX Runtime dispatch overhead than PyTorch's native CPU kernels. The primary engineering win of ONNX here is **serving portability** (a `378.66 KB` self-contained model file runnable in lightweight ONNX-only inference services).

---

## Project Structure

```text
├── main.py                        # FastAPI entrypoint
├── streamlit_app.py               # Streamlit explorer client
├── pyproject.toml                 # Package config & pytest settings
├── requirements.txt               # Runtime dependencies
├── Dockerfile                     # Containerized FastAPI + ONNX service
├── src/cora_gnn/
│   ├── config.py                  # Paths, Planetoid class maps, default seeds
│   ├── datasets.py                # Cached Planetoid loader, homophily stats, k-hop subgraphs
│   ├── models.py                  # MLPNet, SimpleGCN, GATNet, GraphSAGENet
│   ├── baselines.py               # Sparse structural features & Random Forest ablations
│   ├── train.py                   # Multi-seed training & deepcopy early stopping
│   ├── export_onnx.py             # Single-file ONNX export & numerical parity verification
│   ├── benchmark.py               # PyTorch vs. ONNX Runtime latency profiler
│   ├── run_experiments.py         # CLI for multi-dataset ablations & ONNX benchmark
│   └── api.py                     # FastAPI app (/predict, /graph/cora/{id}, /benchmark, /experiments)
├── static/                        # Interactive Web UI (real subgraph canvas, benchmark, ablations)
├── artifacts/                     # Exported ONNX artifact & experiment_results.json
├── notebooks/                     # Clean reproducible research notebook
└── tests/                         # Unit & API integration tests
```

---

## Quickstart

### 1. Setup Environment

```bash
git clone https://github.com/Srivastavarachit01/CORA-Project.git
cd CORA-Project
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Experiments & ONNX Benchmark

```bash
python -m cora_gnn.run_experiments --datasets Cora CiteSeer PubMed
```

### 3. Start the Inference API & Web UI

```bash
uvicorn main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` for the Web UI or `http://127.0.0.1:8000/docs` for Swagger OpenAPI docs.

### 4. (Optional) Start the Streamlit Explorer

```bash
streamlit run streamlit_app.py
```

### 5. Run Tests

```bash
pytest -v
```

### 6. Run with Docker

```bash
docker build -t cora-gnn-systems .
docker run -p 8000:8000 cora-gnn-systems
```
