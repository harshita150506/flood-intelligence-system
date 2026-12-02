# Flood-Sense AI — Godavari Flood Intelligence & Early Warning Platform

An end-to-end machine learning and real-time hydrological forecasting platform for the **Godavari River Basin (Polavaram CWC-006 Telemetry Station)**. Built with **FastAPI**, **SQLite / MySQL 8**, **Scikit-Learn**, and **Chart.js**, it ingests river telemetry into relational storage, computes 29 engineered time-series features for 1-hour and 3-hour forecasting, and persists deterministic flood alerts and inference audit logs.

---

## Key Engineering Highlights

1. **Relational Persistence Layer (SQLite Default + MySQL 8 Ready)**
   - Normalized schema (`stations`, `telemetry_readings`, `prediction_audit_logs`, `flood_alerts`) defined in [`backend/app/db/schema_mysql.sql`](backend/app/db/schema_mysql.sql) and managed by [`DatabaseManager`](backend/app/db/database.py).
   - **Idempotent Ingestion:** `UNIQUE (station_id, recorded_at)` prevents duplicate sensor rows on retries.
   - **Indexed Sliding-Window Lookups:** Composite index `idx_telemetry_station_time (station_id, recorded_at)` serves `ORDER BY recorded_at DESC LIMIT 25` queries in sub-millisecond time.
   - **Atomic Alerting:** Every `HIGH` or `CRITICAL` prediction atomically persists both an audit log row and an unacknowledged alert row in a single database transaction.
   - Zero-config **SQLite** works out of the box locally; switch to **MySQL 8** anytime via `DATABASE_URL` or `docker compose up`.

2. **Leakage-Free Chronological ML Pipeline (29 Engineered Features)**
   - Trained on hourly Central Water Commission (CWC) Polavaram telemetry (`8,969` validated records spanning `2019-09-10` to `2020-12-31`) using a strict **chronological 80/20 split** (`7,175` train / `1,794` held-out test) with zero future-data leakage.
   - Feature set combines temporal indicators (`Year`, `Month`, `Day`, `Hour`, `DayOfWeek`, `Is_Monsoon`), multi-horizon lags (`1h, 3h, 6h, 12h, 24h`), deltas (`change_1h..24h`), and shifted rolling statistics (`mean`, `std`, `max` over `3h, 6h, 12h, 24h`).

3. **Training–Serving Feature Parity (`FeatureEngine`)**
   - [`backend/app/services/feature_engine.py`](backend/app/services/feature_engine.py) computes the exact 29-feature schema used during training across three live modes:
     - **SQL Telemetry Window (`POST /api/telemetry/ingest` & `GET /api/telemetry/latest`):** Reads the latest 25 persisted readings from SQL to compute live features.
     - **Historical Scenario Replay (`scenario_id`):** Evaluates verified CWC snapshots alongside real 12-hour observed history.
     - **What-If Trend Simulation (`water_level` + `trend_rate_per_hour`):** Synthesizes a physically coherent 25-hour trajectory aligned with the simulated rise or recession.

4. **Production API Observability**
   - Attaches `X-Request-Id` and `X-Process-Time-Ms` headers on every HTTP response, validates inputs via Pydantic v2, and serves the interactive dashboard directly from FastAPI at `/`.

---

## System Architecture

```mermaid
flowchart LR
    UI["Dashboard UI (HTML/JS + Chart.js)"] -->|REST JSON| API["FastAPI App + Observability Middleware"]
    API -->|/api/telemetry/ingest| DB["SQLite / MySQL 8 (stations, telemetry_readings, prediction_audit_logs, flood_alerts)"]
    DB -->|Last 25 readings| FE["Feature Engine (29 Lag/Rolling Features)"]
    API -->|/api/predict| FE
    FE --> ML["RandomForest Ensemble (1h & 3h Models)"]
    ML --> RE["Deterministic Risk & Action Engine"]
    RE -->|Atomic TX| DB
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

### Option 1: Local Python + Zero-Config SQLite (Recommended for Local Demo)
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Automatically creates & seeds data/flood_intelligence.db with 8,969 Polavaram records
uvicorn app.main:app --reload --port 8000
```
Open **`http://localhost:8000`** for the dashboard, or **`http://localhost:8000/docs`** for OpenAPI Swagger UI.

### Option 2: Full Stack with MySQL 8 (Docker Compose)
```bash
docker compose up --build
```
This boots a **MySQL 8.0** container initialized with [`schema_mysql.sql`](backend/app/db/schema_mysql.sql) and connects the FastAPI container via `DATABASE_URL=mysql://flood_user:flood_pass@mysql:3306/flood_intelligence`.

### Run Unit & Integration Tests
```bash
cd backend
python -m unittest discover -s tests -v
```

### Run Inference Latency & Accuracy Benchmark
```bash
cd backend
python scripts/benchmark_inference.py
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness status, loaded models, SQL dialect, row counts, uptime |
| `GET` | `/api/stations` | List configured river stations, thresholds, and reading counts |
| `GET` | `/api/telemetry/latest` | Latest SQL-backed 25-hour window forecast and 12h observed series |
| `POST` | `/api/telemetry/ingest` | Idempotently persist new reading into SQL and run 29-feature forecast |
| `GET` | `/api/scenarios` | Verified historical flood scenarios (`NORMAL`, `RAPID_RISE`, `HIGH_WATER`, `EXTREME`) |
| `POST` | `/api/predict` | Run what-if 1h/3h forecast via `scenario_id`, `recent_levels`, or `water_level` + trend |
| `GET` | `/api/models/metrics` | Chronological test metrics (MAE, RMSE, R², P95 error) & feature importances |
| `GET` | `/api/audit-log` | Persistent SQL prediction audit log |
| `GET` | `/api/alerts` | Persistent `HIGH` / `CRITICAL` flood alerts |
| `PATCH` | `/api/alerts/{id}/acknowledge` | Acknowledge an active flood alert in SQL |
