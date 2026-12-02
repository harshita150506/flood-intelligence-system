# Flood-Sense AI — Godavari Flood Intelligence & Early Warning Platform

An end-to-end machine learning and real-time hydrological forecasting platform for the **Godavari River Basin (Polavaram CWC-006 Telemetry Station)**. Built with **FastAPI**, **Scikit-Learn**, and **Chart.js**, it forecasts river water levels 1 hour and 3 hours ahead using 29 engineered time-series features and maps projections to deterministic emergency response protocols.

---

## Key Engineering Highlights

1. **Leakage-Free Chronological ML Pipeline (29 Engineered Features)**
   - Trained on hourly Central Water Commission (CWC) Polavaram telemetry (`8,969` validated records spanning `2019-09-10` to `2020-12-31`) using a strict **chronological 80/20 split** (`7,175` train / `1,794` held-out test) with zero future-data leakage.
   - Feature set combines temporal indicators (`Year`, `Month`, `Day`, `Hour`, `DayOfWeek`, `Is_Monsoon`), multi-horizon lags (`1h, 3h, 6h, 12h, 24h`), deltas (`change_1h..24h`), and shifted rolling statistics (`mean`, `std`, `max` over `3h, 6h, 12h, 24h`).

2. **Training–Serving Feature Parity (`FeatureEngine`)**
   - `backend/app/services/feature_engine.py` computes the exact 29-feature schema used during training (`scripts/feature_engineering.py`), supporting:
     - **Historical Scenario Replay** (`scenario_id`): evaluates exact 29-feature telemetry snapshots and slices real preceding 12-hour observed history from `polavaram_final_ml_dataset.csv`.
     - **Custom Telemetry Sequences** (`recent_levels`): computes live lag, delta, and rolling window features from 25+ hourly readings.
     - **Hydrological Trend Simulation** (`water_level` + `trend_rate_per_hour`): synthesizes a physically coherent 25-hour trajectory so lag and rolling features stay aligned with the simulated surge or recession.

3. **Deterministic Risk & Preventive Response Engine**
   - Evaluates `max(current, predicted_1h, predicted_3h)` alongside 3-hour rate-of-rise (`classify_trend`) across five severity tiers (`NORMAL`, `LOW`, `MODERATE`, `HIGH >= 22.0 m`, `CRITICAL >= 25.0 m`), including rapid-surge escalation (`>= +1.0 m / 3h`) even below static danger levels.

4. **Production API Observability & Auditability**
   - Attaches `X-Request-Id` and `X-Process-Time-Ms` headers on every request, enforces strict Pydantic v2 input bounds (`0.0 <= water_level <= 60.0`, finite float validation), logs every inference into a bounded in-memory audit log (`/api/audit-log`), and serves the interactive dashboard directly from FastAPI at `/`.

---

## System Architecture

```mermaid
flowchart LR
    UI["Dashboard UI (HTML/JS + Chart.js)"] -->|REST JSON| API["FastAPI App + Observability Middleware"]
    API -->|/api/predict| FE["Feature Engine (29 Lag/Rolling Features)"]
    API -->|/api/scenarios| SC["Historical Scenarios Store"]
    API -->|/api/models/metrics| ME["Chronological Backtest Evaluator"]
    FE --> ML["RandomForest Ensemble (1h & 3h Models)"]
    ML --> RE["Deterministic Risk & Action Engine"]
    RE --> AL["Inference Audit Ring Buffer"]
    RE -->|Forecast + History + Drivers| UI
```

---

## Model Performance (Held-Out Chronological Test Set — 1,794 Records)

| Horizon | Algorithm | MAE (m) | RMSE (m) | R² Score |
| --- | --- | --- | --- | --- |
| **1-Hour Ahead** | `RandomForestRegressor (n=150, max_depth=20)` | `0.0194` | `0.0385` | `0.9996` |
| **3-Hour Ahead** | `RandomForestRegressor (n=150, max_depth=20)` | `0.0430` | `0.0860` | `0.9982` |

---

## Local Setup & Quickstart

### Prerequisites
- Python 3.9+

### 1. Install Dependencies & Run Full Stack
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Launch API + Dashboard on http://localhost:8000
uvicorn app.main:app --reload --port 8000
```
Open **`http://localhost:8000`** for the interactive dashboard, or **`http://localhost:8000/docs`** for the OpenAPI Swagger UI.

### 2. Run Unit & Integration Tests
```bash
cd backend
python -m unittest discover -s tests -v
```

### 3. Run Inference Latency & Accuracy Benchmark
```bash
cd backend
python scripts/benchmark_inference.py
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness status, loaded models, dataset record count, uptime |
| `GET` | `/api/telemetry/latest` | Latest Polavaram telemetry reading, 12h observed history, and live forecast |
| `GET` | `/api/scenarios` | Verified historical flood scenarios (`NORMAL`, `RAPID_RISE`, `HIGH_WATER`, `EXTREME`) |
| `POST` | `/api/predict` | Run 1h/3h forecast via `scenario_id`, `recent_levels`, or `water_level` + trend rate |
| `GET` | `/api/models/metrics` | Chronological test metrics (MAE, RMSE, R², P95 error) & feature importances |
| `GET` | `/api/audit-log` | Recent inference audit events with risk tier and server latency (`ms`) |

---

## Repository Layout

```text
flood-intelligence-system/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app factory, middleware & static serving
│   │   ├── config.py                # Thresholds, model/data paths, CORS config
│   │   ├── schemas.py               # Pydantic v2 request/response contracts
│   │   └── services/
│   │       ├── feature_engine.py    # 29-feature lag/rolling pipeline (training parity)
│   │       ├── risk_engine.py       # Deterministic risk tiers & preventive actions
│   │       └── prediction_service.py# Model loading, inference, metrics & audit log
│   ├── main.py                      # Backwards-compatible ASGI entrypoint
│   ├── requirements.txt
│   ├── scripts/
│   │   └── benchmark_inference.py   # p50/p95/p99 latency & backtest verifier
│   └── tests/
│       └── test_flood_intelligence.py
├── frontend/
│   ├── index.html                   # Single-page flood intelligence dashboard
│   ├── style.css
│   └── script.js                    # Chart.js trajectory + scenario & audit controllers
├── models/
│   ├── polavaram_model_1h.pkl
│   └── polavaram_model_3h.pkl
├── data/
│   ├── processed/                   # ML-ready dataset, scenarios, test predictions
│   └── visualizations/              # EDA & model evaluation plots
├── scripts/                         # Offline CWC ingestion, cleaning, training & EDA scripts
└── Dockerfile
```
