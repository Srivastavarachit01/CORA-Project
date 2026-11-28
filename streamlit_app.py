"""
Cora GNN Systems Explorer — Streamlit UI
Talks to the FastAPI service (main.py) serving ONNX Runtime inference,
real citation subgraphs, and PyTorch vs ONNX benchmarks.

Run with:
    streamlit run streamlit_app.py
"""

import json
import os
import random
import subprocess
import sys
import time

import pandas as pd
import requests
import streamlit as st
from streamlit.runtime import exists as _st_runtime_exists

if __name__ == "__main__" and not _st_runtime_exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
    raise SystemExit(stcli.main())

st.set_page_config(
    page_title="Cora GNN Systems Explorer",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

CORA_CLASSES = {
    0: "Case_Based",
    1: "Genetic_Algorithms",
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory",
}

CLASS_COLORS = {
    0: "#e3a548",
    1: "#7fb77e",
    2: "#4fd1c5",
    3: "#8c7ae6",
    4: "#e0705f",
    5: "#5b9bd5",
    6: "#d488b9",
}

FEATURE_DIM = 1433
DEFAULT_API_URL = os.getenv("CORA_API_URL", "http://127.0.0.1:8000")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,500;0,600;1,500&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    html, body, [class*="css"]  { font-family: 'JetBrains Mono', monospace; }
    .stApp {
        background:
          radial-gradient(circle at 12% 8%, rgba(227,165,72,0.06), transparent 40%),
          radial-gradient(circle at 88% 92%, rgba(79,209,197,0.06), transparent 40%),
          #0a0c10;
        color: #e8e6df;
    }
    h1, h2, h3 { font-family: 'Newsreader', serif !important; font-weight: 600 !important; color: #f4f2ea !important; }
    .eyebrow {
        display:inline-flex; align-items:center; gap:8px; font-size:11px; letter-spacing:0.14em;
        text-transform:uppercase; color:#4fd1c5; border:1px solid rgba(79,209,197,0.3);
        background:rgba(79,209,197,0.06); padding:5px 12px; border-radius:100px; margin-bottom:14px;
    }
    section[data-testid="stSidebar"] { background: #12151c; border-right: 1px solid #232733; }
    div[data-testid="stMetric"] { background: #161a22; border: 1px solid #232733; border-radius: 12px; padding: 12px 16px; }
    div[data-testid="stMetricLabel"] { color: #8b90a0 !important; }
    .card { background:#161a22; border:1px solid #232733; border-radius:12px; padding:18px 20px; margin-bottom:14px; }
    .node-tag { font-size:11px; color:#565c6d; letter-spacing:0.05em; }
    .predicted-name { font-family:'Newsreader', serif; font-size:19px; font-weight:600; }
    .conf-text { font-size:11px; color:#8b90a0; }
    .legend-chip {
        display:inline-flex; align-items:center; gap:6px; font-size:11px; color:#8b90a0;
        border:1px solid #1b1f29; padding:5px 10px; border-radius:100px; background:#161a22; margin:2px;
    }
    .legend-sw { width:8px; height:8px; border-radius:50%; display:inline-block; }
    .stButton > button {
        background:#e3a548; color:#171207; border:none; font-weight:700; border-radius:9px;
        font-family:'JetBrains Mono', monospace; letter-spacing:0.02em;
    }
    .stTextInput input, .stTextArea textarea, .stNumberInput input {
        background:#161a22 !important; color:#e8e6df !important; border:1px solid #232733 !important;
    }
    p, li, label, .stCaption { color: #c7cbd6 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _ensure_local_backend(base_url: str) -> bool:
    """Start the local FastAPI ONNX backend automatically if localhost:8000 is not already up."""
    try:
        r = requests.get(f"{base_url}/health", timeout=1.5)
        if r.ok:
            return True
    except Exception:
        pass

    if not base_url.startswith(("http://127.0.0.1:8000", "http://localhost:8000")):
        return False

    app_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    src_dir = os.path.join(app_dir, "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=app_dir,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(60):
        time.sleep(0.5)
        try:
            r = requests.get(f"{base_url}/health", timeout=1.5)
            if r.ok:
                return True
        except Exception:
            continue
    return False


with st.sidebar:
    st.markdown("### Connection")
    api_base = st.text_input("API base URL", value=DEFAULT_API_URL).rstrip("/")
    _ensure_local_backend(api_base)

    health_placeholder = st.empty()
    try:
        res = requests.get(f"{api_base}/health", timeout=5)
        res.raise_for_status()
        data = res.json()
        providers = ", ".join(data.get("providers", [])) or "ready"
        health_placeholder.success(f"online · {providers} · {data.get('model_file', '')}")
    except Exception as exc:
        health_placeholder.error(
            f"API unreachable ({exc}). Start backend with: `.venv/bin/python main.py`"
        )

    st.markdown("---")
    st.markdown("### Model")
    st.caption("SimpleGCN · ONNX Runtime")
    st.markdown(
        f"""
        - **Feature dimension:** {FEATURE_DIM}
        - **Classes:** {len(CORA_CLASSES)}
        - **Dataset:** Cora citation network
        """
    )
    st.markdown("---")
    st.markdown("### Topic legend")
    legend_html = "".join(
        f'<span class="legend-chip"><span class="legend-sw" style="background:{CLASS_COLORS[i]}"></span>{name.replace("_", " ")}</span>'
        for i, name in CORA_CLASSES.items()
    )
    st.markdown(legend_html, unsafe_allow_html=True)

st.markdown('<div class="eyebrow">◆ graph neural network · onnx inference systems</div>', unsafe_allow_html=True)
st.title("Cora GNN Systems Explorer")
st.caption(
    "Real citation-subgraph inspection, multi-seed GNN ablations across Planetoid benchmarks, "
    "and PyTorch CPU vs. ONNX Runtime latency profiling."
)


def render_predictions(data: dict):
    col1, col2 = st.columns(2)
    col1.metric("Nodes in graph", data.get("num_nodes", "–"))
    col2.metric("Edges in graph", data.get("num_edges", "–"))

    for pred in data.get("predictions", []):
        class_id = pred["predicted_class_id"]
        color = CLASS_COLORS[class_id]
        name = pred["predicted_class_name"].replace("_", " ")
        probs = pred.get("probabilities", [])
        conf = probs[class_id] * 100 if probs else 0.0

        truth_str = ""
        if "true_class_name" in pred:
            badge = "✓ Correct" if pred.get("is_correct") else "✗ Misclassified"
            truth_str = f" · True: {pred['true_class_name'].replace('_', ' ')} ({badge}) · Split: {pred.get('split', '-')}, Deg: {pred.get('degree', '-')}"

        st.markdown(
            f"""
            <div class="card">
                <div class="node-tag">NODE #{pred['node_index']}{truth_str}</div>
                <div style="display:flex; align-items:center; gap:8px; margin-top:4px;">
                    <span style="width:10px;height:10px;border-radius:3px;background:{color};display:inline-block;"></span>
                    <span class="predicted-name">{name}</span>
                    <span class="conf-text">{conf:.1f}% confidence</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df = pd.DataFrame(
            {
                "topic": [c.replace("_", " ") for c in CORA_CLASSES.values()],
                "probability": probs,
                "class_id": list(CORA_CLASSES.keys()),
            }
        ).sort_values("probability", ascending=True)

        for _, row in df.iterrows():
            bar_color = CLASS_COLORS[int(row["class_id"])]
            pct = row["probability"] * 100
            bcol1, bcol2, bcol3 = st.columns([2.2, 5, 1])
            with bcol1:
                st.markdown(
                    f"<span style='font-size:12px;color:{'#f4f2ea' if int(row['class_id'])==class_id else '#8b90a0'}'>{row['topic']}</span>",
                    unsafe_allow_html=True,
                )
            with bcol2:
                st.markdown(
                    f'<div style="background:#1b1f29;border-radius:100px;height:8px;overflow:hidden;margin-top:4px;"><div style="width:{pct:.1f}%;height:100%;background:{bar_color};border-radius:100px;"></div></div>',
                    unsafe_allow_html=True,
                )
            with bcol3:
                st.markdown(f"<span style='font-size:11px;color:#565c6d;'>{pct:.1f}%</span>", unsafe_allow_html=True)

        with st.expander("Raw logits"):
            st.code(json.dumps([round(v, 4) for v in pred["logits"]]), language="json")

    if "subgraph" in data and data["subgraph"]:
        sg = data["subgraph"]
        st.subheader(f"Real 1-Hop Citation Subgraph (Node #{sg['center_node']})")
        st.caption(
            f"Degree: {sg['total_degree']} · Local homophily: "
            f"{sg['local_homophily'] if sg['local_homophily'] is not None else 'N/A'}"
        )
        sg_df = pd.DataFrame(sg["nodes"])
        st.dataframe(sg_df, use_container_width=True, hide_index=True)


tab_cora, tab_custom, tab_sys = st.tabs(
    ["Real Cora papers", "Custom graph", "Systems benchmark & ablations"]
)

with tab_cora:
    st.markdown("Query real papers from Cora (0–2707) with ground-truth comparison and real 1-hop neighbors.")
    indices_raw = st.text_input("Node indices (comma-separated)", value="0", key="cora_indices")

    if st.button("Classify these papers", key="run_cora"):
        try:
            indices = [int(x.strip()) for x in indices_raw.split(",") if x.strip() != ""]
            if not indices:
                raise ValueError("enter at least one node index")
        except ValueError as exc:
            st.error(f"Invalid node indices: {exc}")
        else:
            with st.spinner("Running ONNX inference over Cora..."):
                try:
                    res = requests.post(
                        f"{api_base}/predict/cora_node",
                        json={"node_indices": indices, "include_subgraph": len(indices) == 1},
                        timeout=30,
                    )
                    res.raise_for_status()
                    render_predictions(res.json())
                except requests.exceptions.RequestException as exc:
                    st.error(f"Request failed: {exc}")

with tab_custom:
    st.markdown(f"Submit custom node features (each a vector of **{FEATURE_DIM}** numbers) and optional edges.")
    gen_col1, gen_col2 = st.columns([1, 3])
    with gen_col1:
        gen_count = st.number_input("Random nodes", min_value=1, max_value=20, value=4, step=1)
    with gen_col2:
        st.write("")
        st.write("")
        if st.button("Generate random graph", key="gen_random"):
            feats = [[1 if random.random() > 0.94 else 0 for _ in range(FEATURE_DIM)] for _ in range(gen_count)]
            src, dst = [], []
            for i in range(gen_count):
                j = (i + 1) % gen_count
                src += [i, j]
                dst += [j, i]
            st.session_state["custom_features"] = json.dumps(feats)
            st.session_state["custom_edges"] = json.dumps([src, dst])

    features_raw = st.text_area("Node features (JSON array of arrays)", height=140, key="custom_features") or ""
    edges_raw = st.text_area("Edge indices — optional, shape [2, num_edges]", height=90, key="custom_edges") or ""

    if st.button("Classify custom graph", key="run_custom"):
        try:
            features = json.loads(features_raw)
            payload: dict = {"node_features": features}
            if edges_raw.strip():
                payload["edge_indices"] = json.loads(edges_raw)
            res = requests.post(f"{api_base}/predict", json=payload, timeout=30)
            res.raise_for_status()
            render_predictions(res.json())
        except Exception as exc:
            st.error(f"Custom prediction failed: {exc}")

with tab_sys:
    st.subheader("Live PyTorch CPU vs. ONNX Runtime Latency Benchmark")
    if st.button("Run full-graph benchmark (2,708 nodes)"):
        with st.spinner("Benchmarking PyTorch vs. ONNX Runtime..."):
            try:
                res = requests.post(f"{api_base}/benchmark", json={"runs": 15, "warmup": 3}, timeout=60)
                res.raise_for_status()
                bench = res.json()
                c1, c2, c3 = st.columns(3)
                ort_stats = bench["onnx_runtime_cpu"]
                c1.metric("ONNX Mean (ms)", f"{ort_stats['mean_ms']:.2f}")
                c2.metric("ONNX p95 (ms)", f"{ort_stats['p95_ms']:.2f}")
                c3.metric("Speedup vs. PyTorch", f"{bench.get('speedup_onnx_over_pytorch', 'N/A')}x")
                st.json(bench)
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")

    st.subheader("Multi-Dataset Ablation Results")
    try:
        exp_res = requests.get(f"{api_base}/experiments", timeout=10)
        if exp_res.ok:
            exp_data = exp_res.json()
            for ds_name, ds_info in exp_data.get("datasets", {}).items():
                st.markdown(f"**{ds_name}** — {ds_info['stats']}")
                st.dataframe(pd.DataFrame(ds_info["models"]), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python -m cora_gnn.run_experiments` to generate experiment results.")
    except Exception as exc:
        st.warning(f"Could not fetch experiments: {exc}")
