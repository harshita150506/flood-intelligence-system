// Flood-Sense AI Dashboard Controller

const API_BASE =
  window.location.port === "8000" || window.location.protocol === "https:"
    ? ""
    : "http://127.0.0.1:8000";

const el = {
  healthDot: document.getElementById("health-dot"),
  healthText: document.getElementById("health-text"),
  latencyPill: document.getElementById("latency-pill"),
  refTimestamp: document.getElementById("ref-timestamp"),
  predictionMode: document.getElementById("prediction-mode"),
  currentLevel: document.getElementById("current-level"),
  currentMeta: document.getElementById("current-meta"),
  prediction1h: document.getElementById("prediction-1h"),
  prediction3h: document.getElementById("prediction-3h"),
  delta1h: document.getElementById("delta-1h"),
  delta3h: document.getElementById("delta-3h"),
  trendLabel: document.getElementById("trend-label"),
  riskLevel: document.getElementById("risk-level"),
  alertStatus: document.getElementById("alert-status"),
  responsePriority: document.getElementById("response-priority"),
  aiSummary: document.getElementById("ai-summary"),
  recommendations: document.getElementById("recommendations"),
  driversList: document.getElementById("drivers-list"),
  predictForm: document.getElementById("predict-form"),
  waterLevelInput: document.getElementById("water-level-input"),
  trendRateSelect: document.getElementById("trend-rate-select"),
  monsoonSelect: document.getElementById("monsoon-select"),
  predictButton: document.getElementById("predict-button"),
  ingestButton: document.getElementById("ingest-button"),
  simInfo: document.getElementById("sim-info"),
  simError: document.getElementById("sim-error"),
  scenarioGrid: document.getElementById("scenario-grid"),
  metricsSubtitle: document.getElementById("metrics-subtitle"),
  metricsGrid: document.getElementById("metrics-grid"),
  auditTbody: document.getElementById("audit-tbody"),
  alertsTbody: document.getElementById("alerts-tbody"),
  alertCount: document.getElementById("alert-count"),
  tabAudit: document.getElementById("tab-audit"),
  tabAlerts: document.getElementById("tab-alerts"),
  refreshAuditBtn: document.getElementById("refresh-audit-btn"),
};

let waterLevelChart = null;
let activeScenarioId = null;

async function apiFetch(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const msg = body?.error?.message || body?.detail || `HTTP ${response.status}`;
    throw new Error(msg);
  }
  return body;
}

function formatDelta(val) {
  const num = Number(val);
  const sign = num >= 0 ? "+" : "";
  return `${sign}${num.toFixed(3)} m`;
}

function applyDeltaBadge(node, val) {
  const num = Number(val);
  node.textContent = formatDelta(num);
  node.className = "delta-badge";
  if (num > 0.05) node.classList.add("up");
  else if (num < -0.05) node.classList.add("down");
}

function buildChart(observedHistory, pred1h, pred3h, thresholds) {
  const canvas = document.getElementById("waterLevelChart");
  if (!canvas) return;

  const current = observedHistory[observedHistory.length - 1]?.water_level ?? 0;
  const pred2h = (pred1h + pred3h) / 2;

  const labels = [
    ...observedHistory.map((p) => p.label),
    "+1h",
    "+2h",
    "+3h",
  ];

  const observedSeries = [
    ...observedHistory.map((p) => p.water_level),
    null,
    null,
    null,
  ];

  const forecastSeries = [
    ...new Array(Math.max(0, observedHistory.length - 1)).fill(null),
    current,
    pred1h,
    Number(pred2h.toFixed(3)),
    pred3h,
  ];

  const highLine = new Array(labels.length).fill(thresholds?.high ?? 22.0);
  const criticalLine = new Array(labels.length).fill(thresholds?.critical ?? 25.0);

  if (waterLevelChart) {
    waterLevelChart.data.labels = labels;
    waterLevelChart.data.datasets[0].data = observedSeries;
    waterLevelChart.data.datasets[1].data = forecastSeries;
    waterLevelChart.data.datasets[2].data = highLine;
    waterLevelChart.data.datasets[3].data = criticalLine;
    waterLevelChart.update();
    return;
  }

  waterLevelChart = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Observed Level",
          data: observedSeries,
          borderColor: "#0c4a6e",
          backgroundColor: "rgba(12, 74, 110, 0.10)",
          borderWidth: 3,
          pointRadius: 3.5,
          tension: 0.3,
          fill: true,
        },
        {
          label: "AI Forecast",
          data: forecastSeries,
          borderColor: "#c2410c",
          backgroundColor: "rgba(194, 65, 12, 0.08)",
          borderWidth: 3,
          borderDash: [7, 5],
          pointRadius: 4,
          tension: 0.3,
          fill: false,
        },
        {
          label: "High Flood Threshold (22m)",
          data: highLine,
          borderColor: "#f59e0b",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
        },
        {
          label: "Critical Threshold (25m)",
          data: criticalLine,
          borderColor: "#dc2626",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#082f49",
          callbacks: {
            label(ctx) {
              if (ctx.parsed.y === null) return null;
              return `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(3)} m`;
            },
          },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#64748b" } },
        y: {
          title: { display: true, text: "Water Level (m)", color: "#64748b" },
          grid: { color: "rgba(148, 163, 184, 0.18)" },
          ticks: {
            color: "#64748b",
            callback: (v) => `${Number(v).toFixed(1)} m`,
          },
        },
      },
    },
  });
}

function renderDrivers(drivers) {
  el.driversList.innerHTML = "";
  if (!drivers || drivers.length === 0) return;

  const maxImp = Math.max(...drivers.map((d) => d.importance), 1);
  drivers.forEach((d) => {
    const pctWidth = Math.max(4, Math.round((d.importance / maxImp) * 100));
    const row = document.createElement("div");
    row.className = "driver-row";
    row.innerHTML = `
      <div class="driver-meta">
        <span>${d.label}</span>
        <span>val=${d.value.toFixed(3)} &bull; weight=${d.importance.toFixed(1)}%</span>
      </div>
      <div class="driver-bar-track">
        <div class="driver-bar-fill" style="width:${pctWidth}%"></div>
      </div>
    `;
    el.driversList.appendChild(row);
  });
}

function renderPrediction(data) {
  el.latencyPill.textContent = `Inference: ${data.inference_ms.toFixed(2)} ms`;
  el.refTimestamp.textContent = data.reference_timestamp;
  el.predictionMode.textContent = data.scenario_id
    ? `SCENARIO: ${data.scenario_id}`
    : data.mode.replace("_", " ").toUpperCase();

  el.currentLevel.innerHTML = `${data.current_water_level.toFixed(3)} <span>m</span>`;
  el.currentMeta.textContent = `${data.station} station (${data.basin})`;
  el.prediction1h.innerHTML = `${data.predicted_water_level_1h.toFixed(3)} <span>m</span>`;
  el.prediction3h.innerHTML = `${data.predicted_water_level_3h.toFixed(3)} <span>m</span>`;

  applyDeltaBadge(el.delta1h, data.expected_change_1h);
  applyDeltaBadge(el.delta3h, data.expected_change_3h);
  el.trendLabel.textContent = data.water_level_trend;

  const risk = data.flood_risk_level || "NORMAL";
  el.riskLevel.textContent = risk;
  el.riskLevel.className = `risk-badge ${risk.toLowerCase()}`;
  el.alertStatus.textContent = data.alert_status;
  el.responsePriority.textContent = data.response_priority;

  el.aiSummary.textContent =
    `At ${data.current_water_level.toFixed(3)} m, the Random Forest ensemble projects ` +
    `${data.predicted_water_level_1h.toFixed(3)} m (+1h) and ` +
    `${data.predicted_water_level_3h.toFixed(3)} m (+3h), indicating a ` +
    `${data.water_level_trend.toLowerCase()} trajectory (${formatDelta(data.expected_change_3h)}). ` +
    `Classification: ${risk} (${data.alert_status}).`;

  el.recommendations.innerHTML = "";
  (data.recommended_actions || []).forEach((action) => {
    const li = document.createElement("li");
    li.textContent = action;
    el.recommendations.appendChild(li);
  });

  renderDrivers(data.top_drivers);
  buildChart(
    data.observed_history || [],
    data.predicted_water_level_1h,
    data.predicted_water_level_3h,
    data.thresholds
  );
}

async function refreshHealth() {
  const health = await apiFetch("/health");
  el.healthDot.classList.toggle("offline", health.status !== "healthy");
  const dialect = (health.database_dialect || "sql").toUpperCase();
  el.healthText.textContent =
    `${health.status.toUpperCase()} • ${dialect} • ${health.dataset_records.toLocaleString()} ROWS`;
  return health;
}

async function refreshPersistenceTables() {
  try {
    const [auditData, alertsData] = await Promise.all([
      apiFetch("/api/audit-log"),
      apiFetch("/api/alerts"),
    ]);

    const entries = auditData.entries || [];
    if (entries.length === 0) {
      el.auditTbody.innerHTML =
        '<tr><td colspan="8" class="empty-cell">Run a simulation or ingest a reading to populate the SQL audit log.</td></tr>';
    } else {
      el.auditTbody.innerHTML = entries
        .map(
          (e) => `
        <tr>
          <td class="mono">${e.id}</td>
          <td>${e.scenario_id ? `Scenario (${e.scenario_id})` : e.mode}</td>
          <td class="mono">${Number(e.current_water_level).toFixed(3)} m</td>
          <td class="mono">${Number(e.predicted_water_level_1h).toFixed(3)} m</td>
          <td class="mono">${Number(e.predicted_water_level_3h).toFixed(3)} m</td>
          <td>${e.water_level_trend}</td>
          <td><span class="risk-badge ${e.flood_risk_level.toLowerCase()}" style="font-size:11px;padding:2px 8px">${e.flood_risk_level}</span></td>
          <td class="mono">${Number(e.inference_ms).toFixed(2)} ms</td>
        </tr>
      `
        )
        .join("");
    }

    const alerts = alertsData.alerts || [];
    const unackCount = alerts.filter((a) => !a.acknowledged).length;
    el.alertCount.textContent = String(unackCount);

    if (alerts.length === 0) {
      el.alertsTbody.innerHTML =
        '<tr><td colspan="7" class="empty-cell">No HIGH or CRITICAL flood alerts triggered yet.</td></tr>';
    } else {
      el.alertsTbody.innerHTML = alerts
        .map(
          (a) => `
        <tr>
          <td class="mono">#${a.id}</td>
          <td class="mono">${a.prediction_id}</td>
          <td><span class="risk-badge ${a.risk_level.toLowerCase()}" style="font-size:11px;padding:2px 8px">${a.risk_level}</span></td>
          <td>${a.alert_status}</td>
          <td class="mono">${Number(a.peak_projected_level).toFixed(3)} m</td>
          <td>${a.acknowledged ? "Acknowledged" : "ACTIVE"}</td>
          <td>
            ${
              a.acknowledged
                ? '<span class="mono" style="color:#64748b">Closed</span>'
                : `<button type="button" class="ack-btn" data-alert-id="${a.id}">Acknowledge</button>`
            }
          </td>
        </tr>
      `
        )
        .join("");

      el.alertsTbody.querySelectorAll(".ack-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await apiFetch(`/api/alerts/${btn.dataset.alertId}/acknowledge`, { method: "PATCH" });
          await refreshPersistenceTables();
        });
      });
    }
  } catch (err) {
    console.warn("Failed to load persistence tables:", err.message);
  }
}

async function runCustomPrediction(e) {
  e.preventDefault();
  el.simError.hidden = true;
  el.simInfo.hidden = true;

  const waterLevel = parseFloat(el.waterLevelInput.value);
  if (Number.isNaN(waterLevel) || waterLevel < 0 || waterLevel > 60) {
    el.simError.textContent = "Enter a valid water level between 0.0 and 60.0 meters.";
    el.simError.hidden = false;
    return;
  }

  const trendRate = parseFloat(el.trendRateSelect.value);
  const monsoonVal = el.monsoonSelect.value;
  const payload = {
    water_level: waterLevel,
    trend_rate_per_hour: trendRate,
    is_monsoon: monsoonVal === "auto" ? null : monsoonVal === "true",
  };

  activeScenarioId = null;
  highlightActiveScenario();

  el.predictButton.disabled = true;
  el.predictButton.textContent = "Evaluating...";
  try {
    const result = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(result);
    await refreshPersistenceTables();
  } catch (err) {
    el.simError.textContent = err.message;
    el.simError.hidden = false;
  } finally {
    el.predictButton.disabled = false;
    el.predictButton.textContent = "Run What-If Forecast";
  }
}

async function ingestToDatabase() {
  el.simError.hidden = true;
  el.simInfo.hidden = true;

  const waterLevel = parseFloat(el.waterLevelInput.value);
  if (Number.isNaN(waterLevel) || waterLevel < 0 || waterLevel > 60) {
    el.simError.textContent = "Enter a valid water level between 0.0 and 60.0 meters.";
    el.simError.hidden = false;
    return;
  }

  activeScenarioId = null;
  highlightActiveScenario();
  el.ingestButton.disabled = true;
  el.ingestButton.textContent = "Persisting to SQL...";

  try {
    const res = await apiFetch("/api/telemetry/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ station_id: "polavaram", water_level: waterLevel }),
    });
    el.simInfo.textContent =
      `Persisted ${waterLevel.toFixed(3)} m at ${res.recorded_at} into SQL DB ` +
      `(total station rows: ${res.total_station_readings.toLocaleString()}).`;
    el.simInfo.hidden = false;
    renderPrediction(res.forecast);
    await Promise.all([refreshHealth(), refreshPersistenceTables()]);
  } catch (err) {
    el.simError.textContent = err.message;
    el.simError.hidden = false;
  } finally {
    el.ingestButton.disabled = false;
    el.ingestButton.textContent = "Ingest to SQL DB & Forecast";
  }
}

function highlightActiveScenario() {
  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.scenarioId === activeScenarioId);
  });
}

async function runScenario(scenario) {
  el.simError.hidden = true;
  el.simInfo.hidden = true;
  activeScenarioId = scenario.scenario_id;
  highlightActiveScenario();
  el.waterLevelInput.value = scenario.water_level.toFixed(3);

  try {
    const result = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenario.scenario_id }),
    });
    renderPrediction(result);
    await refreshPersistenceTables();
  } catch (err) {
    el.simError.textContent = err.message;
    el.simError.hidden = false;
  }
}

async function loadScenarios() {
  const data = await apiFetch("/api/scenarios");
  const scenarios = data.scenarios || [];
  el.scenarioGrid.innerHTML = "";

  scenarios.forEach((sc) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scenario-btn";
    btn.dataset.scenarioId = sc.scenario_id;

    const badgeClass =
      sc.expected_badge === "CRITICAL"
        ? "critical"
        : sc.expected_badge === "RISING"
        ? "rising"
        : "normal";

    btn.innerHTML = `
      <div class="scenario-top">
        <strong>${sc.title}</strong>
        <span class="scenario-tag ${badgeClass}">${sc.expected_badge}</span>
      </div>
      <div class="scenario-meta mono">${sc.water_level.toFixed(3)} m &bull; ${sc.timestamp.slice(0, 10)}</div>
      <div class="scenario-meta">Actual +3h target: ${sc.actual_target_3h.toFixed(3)} m</div>
    `;
    btn.addEventListener("click", () => runScenario(sc));
    el.scenarioGrid.appendChild(btn);
  });
}

async function loadModelMetrics() {
  const metrics = await apiFetch("/api/models/metrics");
  el.metricsSubtitle.textContent =
    `${metrics.algorithm} | ${metrics.test_records.toLocaleString()} held-out test records ` +
    `(${metrics.test_period_start} to ${metrics.test_period_end})`;

  const renderCard = (m) => `
    <div class="metric-card">
      <h3>${m.horizon} Model</h3>
      <div class="metric-stats">
        <div class="metric-stat"><span>MAE</span><strong>${m.mae_meters.toFixed(4)} m</strong></div>
        <div class="metric-stat"><span>RMSE</span><strong>${m.rmse_meters.toFixed(4)} m</strong></div>
        <div class="metric-stat"><span>R&sup2; Score</span><strong>${m.r2_score.toFixed(4)}</strong></div>
        <div class="metric-stat"><span>P95 Error</span><strong>${m.p95_abs_error_meters.toFixed(4)} m</strong></div>
      </div>
    </div>
  `;

  el.metricsGrid.innerHTML = renderCard(metrics.model_1h) + renderCard(metrics.model_3h);
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      el.tabAudit.hidden = target !== "audit";
      el.tabAlerts.hidden = target !== "alerts";
    });
  });
}

async function bootstrap() {
  setupTabs();
  try {
    await refreshHealth();

    const [latest] = await Promise.all([
      apiFetch("/api/telemetry/latest"),
      loadScenarios(),
      loadModelMetrics(),
      refreshPersistenceTables(),
    ]);

    el.waterLevelInput.value = latest.current_water_level.toFixed(3);
    renderPrediction(latest);
  } catch (err) {
    el.healthDot.classList.add("offline");
    el.healthText.textContent = "API OFFLINE";
    el.aiSummary.textContent = `Backend unavailable (${err.message}). Start FastAPI with uvicorn app.main:app --port 8000.`;
  }
}

el.predictForm.addEventListener("submit", runCustomPrediction);
el.ingestButton.addEventListener("click", ingestToDatabase);
el.refreshAuditBtn.addEventListener("click", refreshPersistenceTables);
document.addEventListener("DOMContentLoaded", bootstrap);
