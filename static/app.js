const TOPIC_CONFIG = {
  "Neural_Networks": { color: "#6366f1", icon: "fa-brain" },
  "Probabilistic_Methods": { color: "#06b6d4", icon: "fa-chart-column" },
  "Reinforcement_Learning": { color: "#10b981", icon: "fa-robot" },
  "Theory": { color: "#f59e0b", icon: "fa-book-open" },
  "Genetic_Algorithms": { color: "#ec4899", icon: "fa-dna" },
  "Rule_Learning": { color: "#8b5cf6", icon: "fa-scale-balanced" },
  "Case_Based": { color: "#f43f5e", icon: "fa-briefcase" }
};

const CLASS_MAPPING = {
  0: "Case_Based",
  1: "Genetic_Algorithms",
  2: "Neural_Networks",
  3: "Probabilistic_Methods",
  4: "Reinforcement_Learning",
  5: "Rule_Learning",
  6: "Theory"
};

let experimentsCache = null;

document.addEventListener("DOMContentLoaded", () => {
  initHealthCheck();
  initTabs();
  initCoraExplorer();
  initCustomPredictor();
  initModelInfo();
  loadExperiments();
});

async function initHealthCheck() {
  const statusBadge = document.getElementById("status-badge");
  const statusText = document.getElementById("status-text");

  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "healthy") {
      statusText.textContent = `ONNX Online (${data.model_file})`;
      statusBadge.style.borderColor = "rgba(16, 185, 129, 0.4)";
    } else {
      statusText.textContent = "Model Offline";
      statusBadge.querySelector(".status-dot").style.backgroundColor = "#f43f5e";
    }
  } catch (err) {
    statusText.textContent = "API Disconnected";
    statusBadge.querySelector(".status-dot").style.backgroundColor = "#f43f5e";
  }
}

function initTabs() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabContents = document.querySelectorAll(".tab-content");

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const tabId = btn.getAttribute("data-tab");
      tabBtns.forEach((b) => b.classList.remove("active"));
      tabContents.forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(tabId).classList.add("active");
    });
  });
}

function initCoraExplorer() {
  const nodeInput = document.getElementById("node-id-input");
  const btnPredict = document.getElementById("btn-predict-cora");
  const btnRandom = document.getElementById("btn-random-node");
  const chips = document.querySelectorAll(".chip[data-node]");

  btnPredict.addEventListener("click", () => {
    const nodeId = parseInt(nodeInput.value, 10);
    if (!Number.isNaN(nodeId) && nodeId >= 0 && nodeId <= 2707) {
      predictCoraNode(nodeId);
    } else {
      alert("Please enter a valid node ID between 0 and 2707.");
    }
  });

  btnRandom.addEventListener("click", () => {
    const randomId = Math.floor(Math.random() * 2708);
    nodeInput.value = randomId;
    predictCoraNode(randomId);
  });

  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const nodeId = parseInt(chip.getAttribute("data-node"), 10);
      nodeInput.value = nodeId;
      predictCoraNode(nodeId);
    });
  });

  predictCoraNode(0);
}

async function predictCoraNode(nodeId) {
  const emptyState = document.getElementById("cora-empty-state");
  const resultsContainer = document.getElementById("cora-results-container");
  const predTopicTitle = document.getElementById("pred-topic-title");
  const predTopicName = document.getElementById("pred-topic-name");
  const predConfidencePct = document.getElementById("pred-confidence-pct");
  const trueTopicName = document.getElementById("true-topic-name");
  const metaPills = document.getElementById("node-meta-pills");
  const probBarsList = document.getElementById("prob-bars-list");
  const rawLogitsCode = document.getElementById("raw-logits-code");
  const graphNodeCount = document.getElementById("graph-node-count");
  const subgraphMeta = document.getElementById("subgraph-meta");
  const neighborList = document.getElementById("neighbor-list");
  const neighborCountLabel = document.getElementById("neighbor-count-label");

  graphNodeCount.textContent = `Node #${nodeId} Context`;

  try {
    const res = await fetch("/predict/cora_node", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node_indices: [nodeId], include_subgraph: true })
    });

    if (!res.ok) throw new Error(`HTTP Error ${res.status}`);

    const data = await res.json();
    const pred = data.predictions[0];

    emptyState.classList.add("hidden");
    resultsContainer.classList.remove("hidden");

    const topicName = pred.predicted_class_name;
    const topicCfg = TOPIC_CONFIG[topicName] || { color: "#6366f1", icon: "fa-graduation-cap" };

    predTopicName.textContent = topicName.replace(/_/g, " ");
    predTopicTitle.querySelector("i").className = `fa-solid ${topicCfg.icon}`;
    predTopicTitle.style.color = topicCfg.color;

    const probs = pred.probabilities || [];
    const maxProb = probs.length ? Math.max(...probs) : 0;
    predConfidencePct.textContent = `${(maxProb * 100).toFixed(1)}%`;
    trueTopicName.textContent = (pred.true_class_name || "Unknown").replace(/_/g, " ");

    const correctnessClass = pred.is_correct ? "pill-good" : "pill-bad";
    const correctnessLabel = pred.is_correct ? "Correct" : "Misclassified";
    metaPills.innerHTML = `
      <span class="meta-pill ${correctnessClass}">${correctnessLabel}</span>
      <span class="meta-pill">Split: ${pred.split}</span>
      <span class="meta-pill">Degree: ${pred.degree}</span>
    `;

    probBarsList.innerHTML = "";
    const paired = probs.map((prob, idx) => ({
      name: CLASS_MAPPING[idx] || `Class_${idx}`,
      prob,
      isTop: prob === maxProb
    })).sort((a, b) => b.prob - a.prob);

    paired.forEach((item) => {
      const cfg = TOPIC_CONFIG[item.name] || { color: "#6366f1" };
      const pctStr = (item.prob * 100).toFixed(1);
      const probItem = document.createElement("div");
      probItem.className = "prob-item";
      probItem.innerHTML = `
        <div class="prob-info">
          <span class="prob-name">${item.name.replace(/_/g, " ")}</span>
          <span class="prob-pct">${pctStr}%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill ${item.isTop ? "highest" : ""}" style="width: 0%; background: ${item.isTop ? cfg.color : ""}"></div>
        </div>
      `;
      probBarsList.appendChild(probItem);
      setTimeout(() => {
        probItem.querySelector(".prob-bar-fill").style.width = `${pctStr}%`;
      }, 40);
    });

    rawLogitsCode.textContent = JSON.stringify(pred.logits.map((v) => Number(v.toFixed(4))), null, 2);

    if (data.subgraph) {
      drawRealCitationSubgraph(data.subgraph);
      const homophilyPct = data.subgraph.local_homophily !== null
        ? `${(data.subgraph.local_homophily * 100).toFixed(1)}%`
        : "N/A";
      subgraphMeta.textContent = `Total 1-hop neighbors: ${data.subgraph.total_degree} · Shown: ${data.subgraph.nodes.length - 1} · Local homophily: ${homophilyPct}`;

      const neighbors = data.subgraph.nodes.filter((n) => n.hop > 0);
      neighborCountLabel.textContent = String(neighbors.length);
      neighborList.innerHTML = neighbors.length
        ? neighbors.map((n) => {
            const cfg = TOPIC_CONFIG[n.true_class_name] || { color: "#94a3b8" };
            return `
              <div class="neighbor-row">
                <span><strong>#${n.node_id}</strong> (${n.split}, deg ${n.degree})</span>
                <span style="color: ${cfg.color}">${n.true_class_name.replace(/_/g, " ")}</span>
              </div>
            `;
          }).join("")
        : "<p class='text-muted'>Isolated node (0 citation edges).</p>";
    }
  } catch (err) {
    console.error("Prediction failed:", err);
    alert(`Failed to get GCN prediction for node ${nodeId}: ${err.message}`);
  }
}

function drawRealCitationSubgraph(subgraph) {
  const canvas = document.getElementById("citation-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  const centerX = width / 2;
  const centerY = height / 2;

  const centerNode = subgraph.nodes.find((n) => n.hop === 0) || subgraph.nodes[0];
  const neighbors = subgraph.nodes.filter((n) => n.node_id !== centerNode.node_id);

  const positions = {};
  positions[centerNode.node_id] = { x: centerX, y: centerY, node: centerNode };

  const radius = Math.min(width, height) * 0.36;
  neighbors.forEach((n, idx) => {
    const angle = (idx * 2 * Math.PI) / Math.max(neighbors.length, 1) - Math.PI / 2;
    positions[n.node_id] = {
      x: centerX + radius * Math.cos(angle),
      y: centerY + radius * Math.sin(angle),
      node: n
    };
  });

  // Draw real citation edges (center-to-neighbor and neighbor-to-neighbor)
  subgraph.edges.forEach((edge) => {
    const src = positions[edge.source];
    const dst = positions[edge.target];
    if (!src || !dst) return;
    const isIncidentToCenter = edge.source === centerNode.node_id || edge.target === centerNode.node_id;
    ctx.strokeStyle = isIncidentToCenter ? "rgba(99, 102, 241, 0.48)" : "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = isIncidentToCenter ? 1.8 : 1.0;
    ctx.beginPath();
    ctx.moveTo(src.x, src.y);
    ctx.lineTo(dst.x, dst.y);
    ctx.stroke();
  });

  // Draw neighbor nodes colored by true topic
  neighbors.forEach((n) => {
    const pos = positions[n.node_id];
    const cfg = TOPIC_CONFIG[n.true_class_name] || { color: "#64748b" };
    ctx.fillStyle = cfg.color;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, 13, 0, 2 * Math.PI);
    ctx.fill();

    ctx.strokeStyle = "rgba(15, 23, 42, 0.9)";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "600 9px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`#${n.node_id}`, pos.x, pos.y);
  });

  // Draw central node
  const centerCfg = TOPIC_CONFIG[centerNode.true_class_name] || { color: "#6366f1" };
  ctx.fillStyle = centerCfg.color;
  ctx.shadowColor = centerCfg.color;
  ctx.shadowBlur = 16;
  ctx.beginPath();
  ctx.arc(centerX, centerY, 21, 0, 2 * Math.PI);
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = "700 11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(`#${centerNode.node_id}`, centerX, centerY);
}

function initCustomPredictor() {
  const numNodesSelect = document.getElementById("num-custom-nodes");
  const radioButtons = document.querySelectorAll("input[name='feature-mode']");
  const payloadEditor = document.getElementById("custom-payload-editor");
  const btnPredictCustom = document.getElementById("btn-predict-custom");

  function updatePayload() {
    const numNodes = parseInt(numNodesSelect.value, 10);
    const mode = document.querySelector("input[name='feature-mode']:checked").value;
    const nodeFeatures = [];

    for (let i = 0; i < numNodes; i++) {
      const vec = new Array(1433).fill(0.0);
      if (mode === "preset_ai") {
        [10, 25, 42, 100, 250, 500, 800, 1200].forEach((idx) => { vec[idx] = 1.0; });
      } else if (mode === "preset_theory") {
        [5, 15, 30, 90, 300, 600, 900, 1400].forEach((idx) => { vec[idx] = 1.0; });
      } else {
        for (let k = 0; k < 10; k++) {
          vec[Math.floor(Math.random() * 1433)] = 1.0;
        }
      }
      nodeFeatures.push(vec);
    }

    const src = [];
    const dst = [];
    for (let i = 0; i < numNodes; i++) {
      const j = (i + 1) % numNodes;
      src.push(i, j);
      dst.push(j, i);
    }

    payloadEditor.value = JSON.stringify({ node_features: nodeFeatures, edge_indices: [src, dst] }, null, 2);
  }

  numNodesSelect.addEventListener("change", updatePayload);
  radioButtons.forEach((r) => r.addEventListener("change", updatePayload));
  updatePayload();

  btnPredictCustom.addEventListener("click", async () => {
    const resultsWrapper = document.getElementById("custom-results-wrapper");
    const resultsGrid = document.getElementById("custom-nodes-results-grid");

    try {
      const payload = JSON.parse(payloadEditor.value);
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || `HTTP ${res.status}`);
      }

      const data = await res.json();
      resultsWrapper.classList.remove("hidden");
      resultsGrid.innerHTML = "";

      data.predictions.forEach((pred) => {
        const topicName = pred.predicted_class_name;
        const cfg = TOPIC_CONFIG[topicName] || { color: "#6366f1", icon: "fa-file" };
        const probs = pred.probabilities || [];
        const maxProb = probs.length ? Math.max(...probs) : 0;

        const card = document.createElement("div");
        card.className = "card glass-card";
        card.innerHTML = `
          <div class="card-header">
            <h3><i class="fa-solid ${cfg.icon}" style="color: ${cfg.color}"></i> Paper #${pred.node_index + 1}</h3>
          </div>
          <div class="card-body">
            <div style="font-size: 1.1rem; font-weight: 700; color: ${cfg.color}; margin-bottom: 0.5rem">
              ${topicName.replace(/_/g, " ")}
            </div>
            <div style="font-size: 0.85rem; color: #9ca3af">
              Confidence: <strong style="color: #10b981">${(maxProb * 100).toFixed(1)}%</strong>
            </div>
          </div>
        `;
        resultsGrid.appendChild(card);
      });
    } catch (err) {
      alert(`Custom prediction error: ${err.message}`);
    }
  });
}

async function initModelInfo() {
  const specFile = document.getElementById("spec-file");
  const specSize = document.getElementById("spec-size");
  const specProvider = document.getElementById("spec-provider");
  const specInputX = document.getElementById("spec-input-x");
  const specInputEdge = document.getElementById("spec-input-edge");
  const specOutput = document.getElementById("spec-output");
  const btnBenchmark = document.getElementById("btn-run-benchmark");
  const benchMs = document.getElementById("bench-ms");
  const benchDetails = document.getElementById("bench-details");

  try {
    const res = await fetch("/info");
    const data = await res.json();
    specFile.textContent = `${data.model_name} (${data.model_file})`;
    specSize.textContent = `${data.file_size_kb} KB`;
    if (data.providers) {
      specProvider.textContent = data.providers.join(", ");
    }
    if (data.graph_stats) {
      document.getElementById("banner-nodes").textContent = data.graph_stats.num_nodes.toLocaleString();
      document.getElementById("banner-edges").textContent = data.graph_stats.num_edges.toLocaleString();
      document.getElementById("banner-features").textContent = data.graph_stats.num_features.toLocaleString();
      document.getElementById("banner-homophily").textContent = data.graph_stats.edge_homophily.toFixed(3);
    }
    if (data.inputs && data.inputs.length >= 2) {
      specInputX.textContent = `${data.inputs[0].name}: [num_nodes, ${data.feature_dimension}]`;
      specInputEdge.textContent = `${data.inputs[1].name}: [2, num_edges]`;
    }
    if (data.outputs && data.outputs.length >= 1) {
      specOutput.textContent = `${data.outputs[0].name}: [num_nodes, ${data.num_classes}]`;
    }
  } catch (err) {
    console.error("Failed to load model info:", err);
  }

  btnBenchmark.addEventListener("click", async () => {
    btnBenchmark.disabled = true;
    btnBenchmark.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Running Benchmark...';
    benchMs.textContent = "...";

    try {
      const res = await fetch("/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runs: 15, warmup: 3 })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const ortStats = data.onnx_runtime_cpu;
      const ptStats = data.pytorch_cpu;

      benchMs.textContent = `${ortStats.mean_ms.toFixed(2)} ms`;
      let html = `
        <div class="bench-grid">
          <div><span>ONNX p50 / p95:</span> <strong>${ortStats.p50_ms} / ${ortStats.p95_ms} ms</strong></div>
          <div><span>ONNX Throughput:</span> <strong>${ortStats.throughput_nodes_per_sec.toLocaleString()} nodes/s</strong></div>
      `;
      if (ptStats) {
        html += `
          <div><span>PyTorch CPU Mean:</span> <strong>${ptStats.mean_ms.toFixed(2)} ms</strong></div>
          <div><span>Speedup (ONNX vs PyTorch):</span> <strong style="color:#10b981">${data.speedup_onnx_over_pytorch}x</strong></div>
          <div><span>Max |Logit Diff|:</span> <strong>${data.max_abs_logit_diff.toExponential(2)}</strong></div>
        `;
      }
      html += "</div>";
      benchDetails.innerHTML = html;
    } catch (err) {
      benchMs.textContent = "Error";
      alert(`Benchmark failed: ${err.message}`);
    } finally {
      btnBenchmark.disabled = false;
      btnBenchmark.innerHTML = '<i class="fa-solid fa-stopwatch"></i> Run PyTorch vs. ONNX Benchmark';
    }
  });
}

async function loadExperiments() {
  const filterRow = document.getElementById("dataset-filter-row");
  const container = document.getElementById("experiments-table-container");

  try {
    const res = await fetch("/experiments");
    if (!res.ok) {
      container.innerHTML = "<p class='text-muted'>Run <code>python -m cora_gnn.run_experiments</code> to populate multi-dataset benchmark results.</p>";
      return;
    }
    experimentsCache = await res.json();
    const datasetNames = Object.keys(experimentsCache.datasets || {});
    if (!datasetNames.length) return;

    filterRow.innerHTML = datasetNames.map((name, idx) =>
      `<button class="chip ${idx === 0 ? "chip-active" : ""}" data-ds="${name}">${name}</button>`
    ).join("");

    filterRow.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        filterRow.querySelectorAll("button").forEach((b) => b.classList.remove("chip-active"));
        btn.classList.add("chip-active");
        renderDatasetExperiments(btn.getAttribute("data-ds"));
      });
    });

    renderDatasetExperiments(datasetNames[0]);
  } catch (err) {
    container.innerHTML = "<p class='text-muted'>Experiment results unavailable.</p>";
  }
}

function renderDatasetExperiments(datasetName) {
  const container = document.getElementById("experiments-table-container");
  const ds = experimentsCache.datasets[datasetName];
  if (!ds) return;

  const stats = ds.stats;
  const rows = ds.models.map((m) => `
    <tr>
      <td><code>${m.model}</code></td>
      <td>${m.ablation}</td>
      <td><strong>${(m.test_accuracy_mean * 100).toFixed(2)}% &plusmn; ${(m.test_accuracy_std * 100).toFixed(2)}%</strong></td>
      <td>${(m.test_macro_f1_mean * 100).toFixed(2)}% &plusmn; ${(m.test_macro_f1_std * 100).toFixed(2)}%</td>
    </tr>
  `).join("");

  container.innerHTML = `
    <div class="ds-summary-line">
      Nodes: <strong>${stats.num_nodes.toLocaleString()}</strong> &bull;
      Edges: <strong>${stats.num_edges.toLocaleString()}</strong> &bull;
      Features: <strong>${stats.num_features.toLocaleString()}</strong> &bull;
      Classes: <strong>${stats.num_classes}</strong> &bull;
      Edge Homophily: <strong>${stats.edge_homophily.toFixed(3)}</strong>
    </div>
    <table class="specs-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Ablation</th>
          <th>Test Accuracy (5 seeds)</th>
          <th>Test Macro-F1 (5 seeds)</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}
