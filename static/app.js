/* app.js — frontend logic for FraudGuard */

// ── Chart instances (kept for destroy/re-create) ──────────────────────────
const charts = {};

// ── Helpers ───────────────────────────────────────────────────────────────
const $  = id => document.getElementById(id);
const show = el => el.classList.remove("hidden");
const hide = el => el.classList.add("hidden");

function setStatus(msg, type = "info") {
  const el = $("upload-status");
  el.textContent = msg;
  el.className   = `status ${type}`;
  show(el);
}

function colorMetric(cardId, value, thresholds) {
  // thresholds: { good: x, warn: y }  — above good=green, above warn=yellow, else red
  const el = document.getElementById(cardId);
  el.classList.remove("good","warn","bad");
  if (value >= thresholds.good) el.classList.add("good");
  else if (value >= thresholds.warn) el.classList.add("warn");
  else el.classList.add("bad");
}

// ── File drop / select ────────────────────────────────────────────────────
let selectedFile = null;
const dropZone   = $("drop-zone");
const fileInput  = $("file-input");
const uploadBtn  = $("upload-btn");

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("active"); });
dropZone.addEventListener("dragleave",   () => dropZone.classList.remove("active"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("active");
  handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", e => handleFile(e.target.files[0]));

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  $("drop-text").textContent = `✓  ${file.name}  (${(file.size/1024).toFixed(1)} KB)`;
  uploadBtn.disabled = false;
  setStatus(`Ready to upload: ${file.name}`, "info");
}

// ── Upload ────────────────────────────────────────────────────────────────
uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  uploadBtn.disabled = true;
  uploadBtn.innerHTML = '<span class="spinner"></span>Uploading…';
  setStatus("Uploading and saving to database…", "info");

  const form = new FormData();
  form.append("file", selectedFile);

  try {
    const res  = await fetch("/upload", { method: "POST", body: form });
    const data = await res.json();

    if (data.error) {
      setStatus("❌  " + data.error, "error");
    } else {
      setStatus(
        `✅  Saved "${data.name}" — ${data.rows} rows  |  Fraud: ${data.fraud}  |  Legit: ${data.legit}`,
        "ok"
      );
      loadDatasets();
    }
  } catch (e) {
    setStatus("❌  Network error: " + e.message, "error");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Save to Database";
  }
});

// ── Load datasets list ─────────────────────────────────────────────────────
async function loadDatasets() {
  const res   = await fetch("/datasets");
  const list  = await res.json();
  const cont  = $("datasets-list");

  if (!list.length) {
    cont.innerHTML = '<p class="muted">No datasets yet.</p>';
    return;
  }

  cont.innerHTML = list.map(d => `
    <div class="dataset-row" id="ds-${d.id}">
      <div class="dataset-info">
        <div class="dataset-name">📄 ${d.name}</div>
        <div class="dataset-meta">
          ${d.row_count.toLocaleString()} rows · ${d.col_count} features ·
          Uploaded ${new Date(d.created_at).toLocaleString()}
        </div>
      </div>
      <div class="dataset-actions">
        <button class="btn success" onclick="analyze(${d.id}, '${d.name}')">
          ▶ Analyze
        </button>
        <button class="btn danger" onclick="removeDataset(${d.id})">
          🗑 Delete
        </button>
      </div>
    </div>
  `).join("");
}

// ── Delete dataset ─────────────────────────────────────────────────────────
async function removeDataset(id) {
  if (!confirm("Delete this dataset?")) return;
  await fetch(`/dataset/${id}`, { method: "DELETE" });
  loadDatasets();
}

// ── Run analysis ───────────────────────────────────────────────────────────
async function analyze(id, name) {
  const btn = document.querySelector(`#ds-${id} .btn.success`);
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Running…'; }

  const resultsSection = $("results-section");
  show(resultsSection);
  $("results-meta").textContent = `Analyzing "${name}" …`;

  // Reset metric cards
  ["val-acc","val-f1","val-auc","val-prec","val-rec"].forEach(id => $(id).textContent = "…");

  try {
    // Run analysis and load fraud records in parallel
    const [res, fraudRes] = await Promise.all([
      fetch(`/analyze/${id}`, { method: "POST" }),
      fetch(`/fraud-records/${id}`)
    ]);

    const data      = await res.json();
    const fraudData = await fraudRes.json();

    if (data.error) {
      $("results-meta").textContent = "❌  " + data.error;
      return;
    }

    $("results-meta").textContent =
      `Dataset: "${name}"  ·  Train: ${data.train_size} rows  ·  Test: ${data.test_size} rows`;

    renderMetrics(data.metrics);
    renderDistChart(data.class_dist);
    renderConfusionMatrix(data.confusion);
    renderROC(data.roc_curve, data.metrics.roc_auc);
    renderFeatureImportance(data.feature_imp);

    // Show fraud records table
    if (!fraudData.error && fraudData.count > 0) {
      renderFraudTable(fraudData.fraud_rows, fraudData.count, name, id);
    }

    resultsSection.scrollIntoView({ behavior: "smooth" });

  } catch (e) {
    $("results-meta").textContent = "❌  Network error: " + e.message;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "▶ Analyze"; }
  }
}

// ── Metric cards ──────────────────────────────────────────────────────────
function renderMetrics(m) {
  $("val-acc").textContent  = (m.accuracy  * 100).toFixed(2) + "%";
  $("val-f1").textContent   = m.f1.toFixed(4);
  $("val-auc").textContent  = m.roc_auc !== null ? m.roc_auc.toFixed(4) : "N/A";
  $("val-prec").textContent = m.precision.toFixed(4);
  $("val-rec").textContent  = m.recall.toFixed(4);

  colorMetric("m-acc",  m.accuracy,  { good: 0.90, warn: 0.75 });
  colorMetric("m-f1",   m.f1,        { good: 0.70, warn: 0.40 });
  if (m.roc_auc !== null) colorMetric("m-auc", m.roc_auc, { good: 0.85, warn: 0.65 });
  colorMetric("m-prec", m.precision, { good: 0.70, warn: 0.40 });
  colorMetric("m-rec",  m.recall,    { good: 0.70, warn: 0.40 });
}

// ── Chart helpers ─────────────────────────────────────────────────────────
function destroyChart(key) {
  if (charts[key]) { charts[key].destroy(); delete charts[key]; }
}

// ── Class distribution (doughnut) ─────────────────────────────────────────
function renderDistChart(dist) {
  destroyChart("dist");
  charts["dist"] = new Chart($("chart-dist"), {
    type: "doughnut",
    data: {
      labels: dist.labels,
      datasets: [{
        data: dist.counts,
        backgroundColor: ["#3182ce", "#e53e3e"],
        borderColor: "#1a1f2e",
        borderWidth: 3,
      }]
    },
    options: {
      plugins: {
        legend: { labels: { color: "#e2e8f0", font: { size: 12 } } }
      }
    }
  });
}

// ── Confusion matrix (bar grouped) ────────────────────────────────────────
function renderConfusionMatrix(cm) {
  destroyChart("cm");
  // cm = [[TN, FP], [FN, TP]]
  const TN = cm[0][0], FP = cm[0][1], FN = cm[1][0], TP = cm[1][1];
  charts["cm"] = new Chart($("chart-cm"), {
    type: "bar",
    data: {
      labels: ["True Negative", "False Positive", "False Negative", "True Positive"],
      datasets: [{
        label: "Count",
        data: [TN, FP, FN, TP],
        backgroundColor: ["#38a169","#e53e3e","#dd6b20","#3182ce"],
        borderRadius: 6,
      }]
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#a0aec0" }, grid: { color: "#2d3748" } },
        y: { ticks: { color: "#a0aec0" }, grid: { color: "#2d3748" } }
      }
    }
  });
}

// ── ROC curve (line) ──────────────────────────────────────────────────────
function renderROC(roc, auc) {
  destroyChart("roc");
  charts["roc"] = new Chart($("chart-roc"), {
    type: "line",
    data: {
      labels: roc.fpr,
      datasets: [
        {
          label: `ROC Curve (AUC = ${auc})`,
          data: roc.tpr,
          borderColor: "#63b3ed",
          backgroundColor: "rgba(99,179,237,0.1)",
          borderWidth: 2,
          pointRadius: 0,
          fill: true,
          tension: 0.3,
        },
        {
          label: "Random (AUC = 0.5)",
          data: roc.fpr,   // diagonal
          borderColor: "#4a5568",
          borderDash: [5, 5],
          borderWidth: 1,
          pointRadius: 0,
          fill: false,
        }
      ]
    },
    options: {
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
      scales: {
        x: {
          title: { display: true, text: "False Positive Rate", color: "#a0aec0" },
          ticks: { color: "#a0aec0", maxTicksLimit: 6 },
          grid:  { color: "#2d3748" },
        },
        y: {
          title: { display: true, text: "True Positive Rate", color: "#a0aec0" },
          ticks: { color: "#a0aec0" },
          grid:  { color: "#2d3748" },
          min: 0, max: 1,
        }
      }
    }
  });
}

// ── Feature importances (horizontal bar) ──────────────────────────────────
function renderFeatureImportance(fi) {
  destroyChart("feat");
  charts["feat"] = new Chart($("chart-feat"), {
    type: "bar",
    data: {
      labels: fi.names,
      datasets: [{
        label: "Importance",
        data: fi.values,
        backgroundColor: fi.values.map((_, i) =>
          `hsl(${210 - i * 10}, 70%, ${60 - i * 2}%)`
        ),
        borderRadius: 5,
      }]
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#a0aec0" }, grid: { color: "#2d3748" } },
        y: { ticks: { color: "#e2e8f0", font: { size: 11 } }, grid: { display: false } }
      }
    }
  });
}

// ── Init ──────────────────────────────────────────────────────────────────
loadDatasets();

// ── Fraud records table ───────────────────────────────────────────────────
let _allFraudRows   = [];
let _fraudDatasetId = null;

function renderFraudTable(rows, count, name, datasetId) {
  _allFraudRows   = rows;
  _fraudDatasetId = datasetId;

  const section = $("fraud-section");
  show(section);
  $("fraud-meta").textContent =
    `${count} fraud transaction${count !== 1 ? "s" : ""} found in "${name}"`;

  buildTable(rows);
  section.scrollIntoView({ behavior: "smooth" });
}

function buildTable(rows) {
  if (!rows.length) return;
  const cols  = Object.keys(rows[0]);
  const thead = $("fraud-thead");
  const tbody = $("fraud-tbody");

  // Header
  thead.innerHTML = "<tr>" +
    cols.map(c => `<th>${c}</th>`).join("") +
    "<th>Class</th></tr>";

  // Rows
  tbody.innerHTML = rows.map(row =>
    "<tr>" +
    cols.map(c => `<td>${parseFloat(row[c]).toFixed(4)}</td>`).join("") +
    `<td><span class="fraud-badge">FRAUD</span></td>` +
    "</tr>"
  ).join("");
}

// Live search filter
$("fraud-search").addEventListener("input", e => {
  const q = e.target.value.toLowerCase();
  const filtered = _allFraudRows.filter(row =>
    Object.values(row).some(v => String(v).toLowerCase().includes(q))
  );
  buildTable(filtered);
});

// Export fraud rows as CSV
$("fraud-export-btn").addEventListener("click", () => {
  if (!_allFraudRows.length) return;
  const cols = Object.keys(_allFraudRows[0]);
  const lines = [
    [...cols, "Class"].join(","),
    ..._allFraudRows.map(row =>
      [...cols.map(c => row[c]), 1].join(",")
    )
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href     = url;
  a.download = `fraud_records_dataset_${_fraudDatasetId}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
});

// ── Generate synthetic CSV ─────────────────────────────────────────────────
$("gen-btn").addEventListener("click", async () => {
  const n          = parseInt($("gen-n").value)     || 5000;
  const fraudRatio = parseFloat($("gen-ratio").value) || 0.02;
  const btn        = $("gen-btn");
  const statusEl   = $("gen-status");

  btn.disabled       = true;
  btn.innerHTML      = '<span class="spinner"></span>Training model & generating…';
  statusEl.className = "status info";
  statusEl.textContent = `⏳ Training diffusion model on CPU — this takes 3–5 minutes. Please wait…`;
  show(statusEl);

  try {
    const res = await fetch("/generate", {
      method : "POST",
      headers: { "Content-Type": "application/json" },
      body   : JSON.stringify({ n_samples: n, fraud_ratio: fraudRatio }),
    });

    if (!res.ok) {
      // Try to parse error JSON
      const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      statusEl.className   = "status error";
      statusEl.textContent = "❌  " + (err.error || "Unknown error");
      return;
    }

    // Trigger browser download
    const blob     = await res.blob();
    const url      = URL.createObjectURL(blob);
    const a        = document.createElement("a");
    a.href         = url;
    a.download     = `synthetic_fraud_data_${n}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    statusEl.className   = "status ok";
    statusEl.textContent = `✅  Downloaded synthetic_fraud_data_${n}.csv  —  ${n} records  |  Fraud: ${Math.round(n * fraudRatio)}  |  DP ε ≤ 3.0`;

  } catch (e) {
    statusEl.className   = "status error";
    statusEl.textContent = "❌  Network error: " + e.message;
  } finally {
    btn.disabled     = false;
    btn.textContent  = "⚡ Generate & Download CSV";
  }
});
