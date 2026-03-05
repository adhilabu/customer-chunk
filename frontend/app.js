/**
 * Telco Churn AI — Algos.ai Frontend
 * All API calls, live polling, Chart.js confusion matrix,
 * feature importance bars, prediction gauge, model history.
 */

const API = 'http://localhost:8000';

// ─── State ────────────────────────────────────────────────────────────────────
let selectedFile = null;
let activeTrainingId = null;
let pollInterval = null;
let confusionChart = null;
let currentMetrics = null;

// ─── DOM refs ─────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ─── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  checkApiHealth();
  setupDropzone();
  setupAlgoSelector();
  setupTrainButton();
  setupPredictButton();
  setupHistoryRefresh();
  loadHistory();
  setInterval(checkApiHealth, 30000);
});

// ─── API Health Check ─────────────────────────────────────────────────────────
async function checkApiHealth() {
  try {
    const res = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    const dot = $('api-status').querySelector('.status-dot');
    const txt = $('api-status').querySelector('.status-text');
    if (res.ok) {
      dot.className = 'status-dot online';
      txt.textContent = 'API Online';
    } else {
      throw new Error();
    }
  } catch {
    const dot = $('api-status').querySelector('.status-dot');
    const txt = $('api-status').querySelector('.status-text');
    dot.className = 'status-dot offline';
    txt.textContent = 'API Offline';
  }
}

// ─── Dropzone ─────────────────────────────────────────────────────────────────
function setupDropzone() {
  const dz = $('dropzone');
  const input = $('csv-input');

  dz.addEventListener('click', () => input.click());
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag-over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
  dz.addEventListener('drop', e => {
    e.preventDefault();
    dz.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  input.addEventListener('change', () => {
    if (input.files[0]) setFile(input.files[0]);
  });

  $('file-remove').addEventListener('click', e => {
    e.stopPropagation();
    clearFile();
  });

  $('use-demo-btn').addEventListener('click', () => {
    // Create a minimal synthetic Telco CSV for demo
    const csv = generateDemoCSV();
    const blob = new Blob([csv], { type: 'text/csv' });
    const file = new File([blob], 'telco_demo.csv', { type: 'text/csv' });
    setFile(file);
  });
}

function setFile(file) {
  if (!file.name.endsWith('.csv')) {
    alert('Please upload a CSV file.');
    return;
  }
  selectedFile = file;
  $('dropzone').classList.add('hidden');
  $('file-info').classList.remove('hidden');
  $('file-name-text').textContent = `${file.name} (${formatBytes(file.size)})`;
  updateTrainButton();
}

function clearFile() {
  selectedFile = null;
  $('csv-input').value = '';
  $('dropzone').classList.remove('hidden');
  $('file-info').classList.add('hidden');
  updateTrainButton();
}

// ─── Algorithm Selector ───────────────────────────────────────────────────────
function setupAlgoSelector() {
  const options = document.querySelectorAll('.algo-option');
  options.forEach(opt => {
    opt.addEventListener('click', () => {
      options.forEach(o => o.classList.remove('selected'));
      opt.classList.add('selected');
      opt.querySelector('input').checked = true;
    });
  });
}

function getSelectedAlgo() {
  const checked = document.querySelector('input[name="algo"]:checked');
  return checked?.value || 'random_forest_classification';
}

function updateTrainButton() {
  $('train-btn').disabled = !selectedFile;
}

// ─── Training ─────────────────────────────────────────────────────────────────
function setupTrainButton() {
  $('train-btn').addEventListener('click', startTraining);
}

async function startTraining() {
  if (!selectedFile) return;

  const algo = getSelectedAlgo();
  const formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('training_type', algo);
  formData.append('data_model_id', 'telco-churn');

  // Show status panel
  showStatusPanel('PENDING', algo);
  setProgress(10);
  setStatusMessage('Uploading dataset...');
  $('train-btn').disabled = true;

  try {
    const res = await fetch(`${API}/datasets/telco-churn/train`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Training request failed');
    }

    const data = await res.json();
    activeTrainingId = data.training_id;

    $('status-training-id').textContent = `ID: ${activeTrainingId}`;
    setProgress(25);
    setStatusMessage(`Training enqueued. Dataset: ${data.dataset_info?.rows?.toLocaleString() ?? '?'} rows · Churn rate: ${data.dataset_info?.churn_rate_pct ?? '?'}%`);

    // Start polling
    startPolling(activeTrainingId);

  } catch (err) {
    showStatusFailed(err.message);
    $('train-btn').disabled = false;
  }
}

function startPolling(trainingId) {
  clearInterval(pollInterval);
  let progress = 30;

  pollInterval = setInterval(async () => {
    try {
      const res = await fetch(`${API}/train/${trainingId}/status`);
      if (!res.ok) return;
      const data = await res.json();

      const status = data.status;
      $('status-label').textContent = status;

      if (status === 'RUNNING') {
        progress = Math.min(progress + 8, 90);
        setProgress(progress);
        setStatusMessage('Model training in progress...');
        setPulse('running');
      } else if (status === 'COMPLETED') {
        clearInterval(pollInterval);
        setProgress(100);
        setStatusMessage('✅ Training complete! Metrics loaded below.');
        setPulse('done');
        showMetrics(data.metrics, data.training_type);
        // Pre-fill predict training ID
        $('predict-training-id').value = trainingId;
        loadHistory();
        $('train-btn').disabled = false;
      } else if (status === 'FAILED') {
        clearInterval(pollInterval);
        setProgress(100);
        showStatusFailed(data.error_message || 'Training failed');
        $('train-btn').disabled = false;
      }
    } catch {
      // network blip — keep polling
    }
  }, 1800);
}

// ─── Status Panel helpers ─────────────────────────────────────────────────────
function showStatusPanel(status, algo) {
  $('status-panel').classList.remove('hidden');
  $('metrics-dashboard').classList.add('hidden');
  $('status-label').textContent = status;
  $('status-algo-badge').textContent = labelForAlgo(algo);
  $('status-training-id').textContent = '';
  setPulse('running');
}

function setProgress(pct) {
  $('progress-bar').style.width = `${pct}%`;
}

function setStatusMessage(msg) {
  $('status-message').textContent = msg;
}

function setPulse(state) {
  const el = $('pulse-ring');
  el.className = 'pulse-ring';
  if (state === 'done') el.classList.add('done');
  if (state === 'failed') el.classList.add('failed');
}

function showStatusFailed(msg) {
  $('status-label').textContent = 'FAILED';
  $('status-message').textContent = `❌ ${msg?.slice(0, 200) ?? 'Unknown error'}`;
  setPulse('failed');
  $('progress-bar').style.background = 'var(--accent-red)';
}

// ─── Metrics ──────────────────────────────────────────────────────────────────
function showMetrics(metrics, trainingType) {
  if (!metrics) return;
  currentMetrics = metrics;

  $('metrics-dashboard').classList.remove('hidden');
  $('metrics-dashboard').classList.add('animate-in');
  $('metrics-training-badge').textContent = labelForAlgo(trainingType);

  // Animated counter helpers
  animateValue('val-accuracy', metrics.accuracy, v => `${(v * 100).toFixed(1)}%`);
  animateValue('val-precision', metrics.precision, v => `${(v * 100).toFixed(1)}%`);
  animateValue('val-recall', metrics.recall, v => `${(v * 100).toFixed(1)}%`);
  animateValue('val-f1', metrics.f1, v => `${(v * 100).toFixed(1)}%`);
  animateValue('val-fp', metrics.false_positives, v => Math.round(v).toString());
  animateValue('val-fn', metrics.false_negatives, v => Math.round(v).toString());

  // Progress bars
  setTimeout(() => {
    setBar('bar-accuracy', metrics.accuracy);
    setBar('bar-precision', metrics.precision);
    setBar('bar-recall', metrics.recall);
    setBar('bar-f1', metrics.f1);
  }, 100);

  // Confusion matrix
  renderConfusionMatrix(metrics.confusion_matrix);

  // Feature importance (show section if available)
  if (metrics.feature_importances) {
    renderFeatureImportance(metrics.feature_importances);
  }

  // Use for predict button
  $('use-for-predict-btn').onclick = () => {
    $('predict-training-id').value = activeTrainingId || '';
    document.getElementById('predict-section').scrollIntoView({ behavior: 'smooth' });
  };
}

function setBar(id, value) {
  const el = $(id);
  if (el) el.style.width = `${(value * 100).toFixed(1)}%`;
}

function animateValue(id, target, fmt) {
  const el = $(id);
  if (!el) return;
  const start = 0;
  const duration = 900;
  const startTime = performance.now();
  const step = now => {
    const p = Math.min((now - startTime) / duration, 1);
    const ease = 1 - Math.pow(1 - p, 3);
    el.textContent = fmt(start + (target - start) * ease);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ─── Confusion Matrix Chart ───────────────────────────────────────────────────
function renderConfusionMatrix(cm) {
  if (!cm || cm.length < 2) return;
  const [[tn, fp], [fn, tp]] = cm;

  if (confusionChart) confusionChart.destroy();

  const ctx = $('confusion-chart').getContext('2d');
  confusionChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['TN', 'FP', 'FN', 'TP'],
      datasets: [{
        data: [tn, fp, fn, tp],
        backgroundColor: [
          'rgba(16,185,129,0.7)',
          'rgba(245,158,11,0.7)',
          'rgba(239,68,68,0.7)',
          'rgba(59,130,246,0.7)',
        ],
        borderColor: [
          'rgba(16,185,129,1)',
          'rgba(245,158,11,1)',
          'rgba(239,68,68,1)',
          'rgba(59,130,246,1)',
        ],
        borderWidth: 1,
        borderRadius: 5,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.raw} samples`,
            title: ctx => ({ TN: 'True Negative', FP: 'False Positive', FN: 'False Negative', TP: 'True Positive' })[ctx[0].label],
          },
        },
      },
      scales: {
        x: {
          ticks: { color: '#94A3B8', font: { size: 11 } },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          ticks: { color: '#94A3B8', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
      },
    },
  });
}

// ─── Feature Importance ───────────────────────────────────────────────────────
function renderFeatureImportance(fi) {
  $('fi-section').classList.remove('hidden');
  const container = $('fi-bars');
  container.innerHTML = '';

  const entries = Object.entries(fi).sort((a, b) => b[1] - a[1]);
  const max = entries[0]?.[1] || 1;

  entries.forEach(([name, val]) => {
    const pct = ((val / max) * 100).toFixed(1);
    const row = document.createElement('div');
    row.className = 'fi-row';
    row.innerHTML = `
      <span class="fi-name">${name}</span>
      <div class="fi-track"><div class="fi-fill" style="width:0%" data-pct="${pct}"></div></div>
      <span class="fi-pct">${(val * 100).toFixed(1)}%</span>
    `;
    container.appendChild(row);
  });

  // Animate bars
  setTimeout(() => {
    container.querySelectorAll('.fi-fill').forEach(el => {
      el.style.width = `${el.dataset.pct}%`;
    });
  }, 200);
}

// ─── Prediction ───────────────────────────────────────────────────────────────
function setupPredictButton() {
  $('predict-btn').addEventListener('click', runPrediction);
}

async function runPrediction() {
  const trainingId = $('predict-training-id').value.trim();
  if (!trainingId) {
    alert('Please enter a Training ID (or train a model first).');
    return;
  }

  $('predict-btn').disabled = true;
  $('predict-btn').textContent = '⏳ Predicting...';

  const payload = {
    training_id: trainingId,
    features_override: {
      tenure: parseFloat($('feat-tenure').value) || 0,
      MonthlyCharges: parseFloat($('feat-monthly').value) || 0,
      TotalCharges: parseFloat($('feat-total').value) || 0,
      SeniorCitizen: parseInt($('feat-senior').value) || 0,
    },
  };

  const nlQuery = $('nl-query').value.trim();
  if (nlQuery) payload.user_query = nlQuery;

  try {
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Prediction failed');

    showPredictionResult(data);
  } catch (err) {
    alert(`Prediction Error: ${err.message}`);
  } finally {
    $('predict-btn').disabled = false;
    $('predict-btn').textContent = '🔮 Predict Churn Risk';
  }
}

function showPredictionResult(data) {
  $('result-placeholder').classList.add('hidden');
  const card = $('result-card');
  card.classList.remove('hidden', 'churn-yes', 'churn-no', 'animate-in');
  void card.offsetWidth; // trigger reflow for animation

  const isChurn = data.prediction === 'Yes';
  card.classList.add('animate-in', isChurn ? 'churn-yes' : 'churn-no');

  $('result-icon').textContent = isChurn ? '⚠️' : '✅';
  $('result-label').textContent = isChurn ? 'High Churn Risk' : 'Low Churn Risk';

  const conf = data.confidence !== null ? `${(data.confidence * 100).toFixed(1)}% confidence` : '';
  $('result-confidence').textContent = conf;

  // Gauge — 0 = green end, 1 = red end
  const churnProb = data.probabilities?.Yes ?? (isChurn ? data.confidence ?? 0.8 : 1 - (data.confidence ?? 0.8));
  animateGauge(churnProb);
  $('gauge-pct').textContent = `${(churnProb * 100).toFixed(0)}%`;

  // Probability chips
  const probRow = $('prob-row');
  probRow.innerHTML = '';
  if (data.probabilities) {
    Object.entries(data.probabilities).forEach(([cls, p]) => {
      const chip = document.createElement('div');
      chip.className = `prob-chip ${cls === 'Yes' ? 'yes' : 'no'}`;
      chip.textContent = `${cls}: ${(p * 100).toFixed(1)}%`;
      probRow.appendChild(chip);
    });
  }
}

function animateGauge(prob) {
  // Half-circle: total arc length ≈ 251px
  const totalLength = 251;
  const offset = totalLength - (prob * totalLength);
  const path = $('gauge-path');
  path.style.transition = 'stroke-dashoffset 0.8s cubic-bezier(0.4,0,0.2,1)';
  path.style.strokeDashoffset = offset.toString();
}

// ─── History ──────────────────────────────────────────────────────────────────
function setupHistoryRefresh() {
  $('refresh-history-btn').addEventListener('click', loadHistory);
}

async function loadHistory() {
  try {
    const res = await fetch(`${API}/models?limit=30`);
    if (!res.ok) return;
    const data = await res.json();
    renderHistory(data);
  } catch {
    $('history-tbody').innerHTML = `<tr><td colspan="8" class="table-empty">Could not load history — is the API running?</td></tr>`;
  }
}

function renderHistory(runs) {
  const tbody = $('history-tbody');
  if (!runs.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="table-empty">No training runs yet. Upload a CSV to start!</td></tr>`;
    return;
  }

  tbody.innerHTML = runs.map(r => {
    const m = r.metrics || {};
    const acc = m.accuracy != null ? `${(m.accuracy * 100).toFixed(1)}%` : '—';
    const f1 = m.f1 != null ? `${(m.f1 * 100).toFixed(1)}%` : '—';
    const rec = m.recall != null ? `${(m.recall * 100).toFixed(1)}%` : '—';
    const date = r.created_at ? new Date(r.created_at).toLocaleString() : '—';
    const shortId = r.id?.slice(0, 8) + '…';

    return `
      <tr onclick="loadRunMetrics('${r.id}', '${r.training_type}')">
        <td class="monospace" title="${r.id}">${shortId}</td>
        <td>${labelForAlgo(r.training_type)}</td>
        <td><span class="badge badge-${r.status?.toLowerCase()}">${r.status}</span></td>
        <td>${acc}</td>
        <td>${f1}</td>
        <td>${rec}</td>
        <td>${date}</td>
        <td>
          <button class="btn btn-sm btn-outline" onclick="event.stopPropagation(); copyToClipboard('${r.id}')">
            Copy ID
          </button>
        </td>
      </tr>
    `;
  }).join('');
}

async function loadRunMetrics(trainingId, trainingType) {
  try {
    const res = await fetch(`${API}/train/${trainingId}/status`);
    if (!res.ok) return;
    const data = await res.json();

    if (data.metrics) {
      activeTrainingId = trainingId;
      $('status-panel').classList.remove('hidden');
      $('status-label').textContent = data.status;
      $('status-training-id').textContent = `ID: ${trainingId}`;
      $('status-algo-badge').textContent = labelForAlgo(trainingType);
      setProgress(100);
      setStatusMessage('Loaded from history');
      setPulse(data.status === 'COMPLETED' ? 'done' : data.status === 'FAILED' ? 'failed' : 'running');

      showMetrics(data.metrics, trainingType);
      $('predict-training-id').value = trainingId;

      document.getElementById('train-section').scrollIntoView({ behavior: 'smooth' });
    }
  } catch { }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function labelForAlgo(key) {
  const map = {
    random_forest_classification: '🌲 Random Forest',
    gradient_boosting_classification: '🚀 Gradient Boosting',
    logistic_regression_classification: '📐 Logistic Regression',
    svm_classification: '⚡ SVM (RBF)',
    decision_tree_classification: '🌿 Decision Tree',
    knn_classification: '🎯 KNN (k=5)',
  };
  return map[key] || key || '—';
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function copyToClipboard(text) {
  navigator.clipboard.writeText(text).then(() => {
    // brief toast would go here
  });
}

// ─── Demo CSV Generator ───────────────────────────────────────────────────────
function generateDemoCSV() {
  const header = 'customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn';

  const rows = [];
  const rand = (min, max) => Math.floor(Math.random() * (max - min + 1)) + min;
  const pick = arr => arr[Math.floor(Math.random() * arr.length)];

  for (let i = 0; i < 200; i++) {
    const tenure = rand(0, 72);
    const monthly = (rand(180, 1200) / 10).toFixed(2);
    const total = tenure === 0 ? '' : (tenure * parseFloat(monthly) * (0.9 + Math.random() * 0.2)).toFixed(2);
    const churn = Math.random() < 0.27 ? 'Yes' : 'No';
    rows.push([
      `CUST-${1000 + i}`,
      pick(['Male', 'Female']),
      pick([0, 1]),
      pick(['Yes', 'No']),
      pick(['Yes', 'No']),
      tenure,
      pick(['Yes', 'No']),
      pick(['No', 'Yes', 'No phone service']),
      pick(['DSL', 'Fiber optic', 'No']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Yes', 'No', 'No internet service']),
      pick(['Month-to-month', 'One year', 'Two year']),
      pick(['Yes', 'No']),
      pick(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']),
      monthly,
      total,
      churn,
    ].join(','));
  }

  return [header, ...rows].join('\n');
}
