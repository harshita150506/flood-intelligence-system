"""Model lifecycle, SQL-backed telemetry, inference execution, evaluation metrics, and alerting."""

from datetime import datetime, timedelta, timezone
import os
import time
from typing import Any, Dict, List, Optional
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.config import Settings, settings
from app.db.database import DatabaseManager
from app.schemas import FloodPredictRequest, TelemetryIngestRequest
from app.services.feature_engine import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    TIME_COL,
    WATER_LEVEL_COL,
    build_feature_vector,
    build_synthetic_history_window,
    extract_history_window,
    resolve_reference_timestamp,
    synthesize_recent_series,
)
from app.services.risk_engine import assess_flood_risk


_SCENARIO_META: Dict[str, Dict[str, str]] = {
    "NORMAL": {
        "title": "Normal Baseflow",
        "description": "Dry-season steady flow at Polavaram (March 2020).",
        "expected_badge": "NORMAL",
    },
    "RAPID_RISE": {
        "title": "Monsoon Rapid Rise",
        "description": "Early monsoon inflow surge (+0.59m over 3h, June 2020).",
        "expected_badge": "RISING",
    },
    "HIGH_WATER": {
        "title": "High Flood Stage",
        "description": "Severe Godavari monsoon flood peak (August 2020).",
        "expected_badge": "CRITICAL",
    },
    "EXTREME": {
        "title": "Extreme Flood Surge",
        "description": "Peak historical flood surge above danger mark (August 2020).",
        "expected_badge": "CRITICAL",
    },
}


class FloodIntelligenceService:
    """Loads trained models, manages SQL persistence, and serves predictions and analytics."""

    def __init__(self, cfg: Settings = settings, database_url: Optional[str] = None) -> None:
        self.cfg = cfg
        self.db_url = database_url or os.getenv("DATABASE_URL", cfg.database_url)
        self.db = DatabaseManager(self.db_url)
        self.model_1h: Any = None
        self.model_3h: Any = None
        self.dataset: Optional[pd.DataFrame] = None
        self.scenarios: Optional[pd.DataFrame] = None
        self.predictions_df: Optional[pd.DataFrame] = None
        self._metrics_cache: Optional[Dict[str, Any]] = None
        self.started_at = time.monotonic()

    def load(self, database_url: Optional[str] = None) -> None:
        """Load models, CSV reference artifacts, and initialize/seed the SQL database."""
        if database_url is not None:
            self.db_url = database_url
            self.db = DatabaseManager(database_url)
        else:
            env_url = os.getenv("DATABASE_URL")
            if env_url and env_url != self.db_url:
                self.db_url = env_url
                self.db = DatabaseManager(env_url)

        if self.cfg.model_1h_path.exists():
            self.model_1h = joblib.load(self.cfg.model_1h_path)
        if self.cfg.model_3h_path.exists():
            self.model_3h = joblib.load(self.cfg.model_3h_path)

        if self.cfg.dataset_path.exists():
            df = pd.read_csv(self.cfg.dataset_path)
            df[TIME_COL] = pd.to_datetime(df[TIME_COL])
            self.dataset = df.sort_values(TIME_COL).reset_index(drop=True)

        if self.cfg.scenarios_path.exists():
            sc = pd.read_csv(self.cfg.scenarios_path)
            sc[TIME_COL] = pd.to_datetime(sc[TIME_COL])
            self.scenarios = sc

        if self.cfg.predictions_path.exists():
            pred_df = pd.read_csv(self.cfg.predictions_path)
            pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"])
            self.predictions_df = pred_df.sort_values("timestamp").reset_index(drop=True)

        self.db.init_schema()
        t = self.cfg.thresholds
        self.db.ensure_station(
            station_id=self.cfg.station_id,
            station_name=self.cfg.station_name,
            basin_name=self.cfg.basin_name,
            low=t.low,
            moderate=t.moderate,
            high=t.high,
            critical=t.critical,
        )
        if self.dataset is not None and len(self.dataset) > 0:
            rows = zip(
                self.dataset[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S"),
                self.dataset[WATER_LEVEL_COL].astype(float),
            )
            self.db.seed_telemetry_if_empty(self.cfg.station_id, rows)

        self._metrics_cache = None

    @property
    def is_ready(self) -> bool:
        return (
            self.model_1h is not None
            and self.model_3h is not None
            and self.dataset is not None
            and len(self.dataset) > 0
        )

    def health_status(self) -> Dict[str, Any]:
        db_info = self.db.summary_counts()
        return {
            "status": "healthy" if self.is_ready else "degraded",
            "service": self.cfg.app_name,
            "version": self.cfg.app_version,
            "station": self.cfg.station_name,
            "basin": self.cfg.basin_name,
            "model_1h_loaded": self.model_1h is not None,
            "model_3h_loaded": self.model_3h is not None,
            "dataset_loaded": self.dataset is not None,
            "dataset_records": db_info["telemetry_rows"],
            "feature_count": len(FEATURE_COLUMNS),
            "uptime_seconds": round(time.monotonic() - self.started_at, 1),
            **db_info,
        }

    def _thresholds_dict(self) -> Dict[str, float]:
        t = self.cfg.thresholds
        return {
            "low": t.low,
            "moderate": t.moderate,
            "high": t.high,
            "critical": t.critical,
        }

    def _top_drivers(self, input_df: pd.DataFrame, limit: int = 6) -> List[Dict[str, Any]]:
        if self.model_3h is None or not hasattr(self.model_3h, "feature_importances_"):
            return []
        importances = self.model_3h.feature_importances_
        row = input_df.iloc[0]
        ranked = sorted(
            zip(FEATURE_COLUMNS, importances),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]
        return [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": round(float(row[feat]), 4),
                "importance": round(float(imp) * 100.0, 2),
            }
            for feat, imp in ranked
        ]

    def _persist_audit_and_alert(self, result: Dict[str, Any], pred_1h: float, pred_3h: float) -> None:
        prediction_id = str(uuid.uuid4())[:8]
        executed_at = datetime.now(timezone.utc).isoformat()
        audit_entry = {
            "id": prediction_id,
            "station_id": self.cfg.station_id,
            "mode": result["mode"],
            "scenario_id": result.get("scenario_id"),
            "reference_timestamp": result["reference_timestamp"],
            "current_water_level": result["current_water_level"],
            "predicted_water_level_1h": result["predicted_water_level_1h"],
            "predicted_water_level_3h": result["predicted_water_level_3h"],
            "expected_change_1h": result["expected_change_1h"],
            "expected_change_3h": result["expected_change_3h"],
            "water_level_trend": result["water_level_trend"],
            "flood_risk_level": result["flood_risk_level"],
            "inference_ms": result["inference_ms"],
            "executed_at": executed_at,
        }
        alert_entry = None
        if result["flood_risk_level"] in ("HIGH", "CRITICAL"):
            alert_entry = {
                "risk_level": result["flood_risk_level"],
                "alert_status": result["alert_status"],
                "peak_projected_level": round(
                    max(result["current_water_level"], pred_1h, pred_3h), 3
                ),
            }
        self.db.insert_audit_and_alert(audit_entry, alert_entry)

    def get_audit_log(self) -> List[Dict[str, Any]]:
        return self.db.get_audit_logs(limit=50)

    def list_alerts(self) -> List[Dict[str, Any]]:
        return self.db.list_alerts(limit=30)

    def acknowledge_alert(self, alert_id: int) -> Optional[Dict[str, Any]]:
        return self.db.acknowledge_alert(alert_id)

    def list_stations(self) -> List[Dict[str, Any]]:
        return self.db.list_stations()

    def _run_inference(
        self,
        input_df: pd.DataFrame,
        current_level: float,
        mode: str,
        scenario_id: Optional[str],
        reference_timestamp: str,
        observed_history: List[Dict[str, Any]],
        record_audit: bool = True,
    ) -> Dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("AI models or dataset are not loaded.")

        t0 = time.perf_counter()
        pred_1h = float(self.model_1h.predict(input_df)[0])
        pred_3h = float(self.model_3h.predict(input_df)[0])
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        change_1h = pred_1h - current_level
        change_3h = pred_3h - current_level
        assessment = assess_flood_risk(
            current_level=current_level,
            pred_1h=pred_1h,
            pred_3h=pred_3h,
            thresholds=self.cfg.thresholds,
        )

        result = {
            "station": self.cfg.station_name,
            "basin": self.cfg.basin_name,
            "mode": mode,
            "scenario_id": scenario_id,
            "reference_timestamp": reference_timestamp,
            "current_water_level": round(current_level, 3),
            "predicted_water_level_1h": round(pred_1h, 3),
            "predicted_water_level_3h": round(pred_3h, 3),
            "expected_change_1h": round(change_1h, 3),
            "expected_change_3h": round(change_3h, 3),
            "water_level_trend": assessment.trend,
            "flood_risk_level": assessment.risk_level,
            "alert_status": assessment.alert_status,
            "response_priority": assessment.response_priority,
            "recommended_actions": assessment.recommended_actions,
            "observed_history": observed_history,
            "top_drivers": self._top_drivers(input_df),
            "thresholds": self._thresholds_dict(),
            "inference_ms": inference_ms,
        }
        if record_audit:
            self._persist_audit_and_alert(result, pred_1h, pred_3h)
        return result

    def predict(self, req: FloodPredictRequest) -> Dict[str, Any]:
        """Execute prediction from a scenario_id, explicit 25h telemetry, or scalar + trend."""
        if not self.is_ready:
            raise RuntimeError("AI models or dataset are not loaded.")

        if req.scenario_id is not None:
            return self.predict_scenario(req.scenario_id)

        if req.recent_levels is not None:
            series = list(req.recent_levels)
            current_level = float(series[-1])
            ref_time = resolve_reference_timestamp(current_level, req.is_monsoon)
            input_df = build_feature_vector(series, ref_time, is_monsoon=req.is_monsoon)
            history = build_synthetic_history_window(series, ref_time, hours=12)
            return self._run_inference(
                input_df=input_df,
                current_level=current_level,
                mode="telemetry_sequence",
                scenario_id=None,
                reference_timestamp=ref_time.strftime("%Y-%m-%d %H:%M:%S"),
                observed_history=history,
            )

        if req.water_level is None:
            raise ValueError("Provide either water_level, recent_levels, or scenario_id.")

        current_level = float(req.water_level)
        ref_time = resolve_reference_timestamp(current_level, req.is_monsoon)
        series = synthesize_recent_series(current_level, req.trend_rate_per_hour, hours=25)
        input_df = build_feature_vector(series, ref_time, is_monsoon=req.is_monsoon)
        history = build_synthetic_history_window(series, ref_time, hours=12)
        return self._run_inference(
            input_df=input_df,
            current_level=current_level,
            mode="simulation",
            scenario_id=None,
            reference_timestamp=ref_time.strftime("%Y-%m-%d %H:%M:%S"),
            observed_history=history,
        )

    def ingest_telemetry(self, req: TelemetryIngestRequest) -> Dict[str, Any]:
        """Persist a new telemetry reading into SQL and forecast from the latest 25 DB rows."""
        if not self.is_ready:
            raise RuntimeError("AI models or dataset are not loaded.")

        if req.station_id != self.cfg.station_id:
            raise KeyError(f"Unknown station_id: {req.station_id}")

        if req.recorded_at:
            ts_str = req.recorded_at.strip()
        else:
            latest_ts = self.db.get_latest_recorded_at(req.station_id)
            if latest_ts:
                parsed = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S") + timedelta(hours=1)
                ts_str = parsed.strftime("%Y-%m-%d %H:%M:%S")
            else:
                ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        inserted = self.db.insert_telemetry_reading(
            station_id=req.station_id,
            recorded_at=ts_str,
            water_level_m=req.water_level,
            source="live_sensor",
        )
        forecast = self._forecast_from_db_window(mode="db_ingest", record_audit=True)
        total_readings = self.db.count_telemetry(req.station_id)

        return {
            "ingested": inserted,
            "duplicate": not inserted,
            "station_id": req.station_id,
            "recorded_at": ts_str,
            "total_station_readings": total_readings,
            "forecast": forecast,
        }

    def _forecast_from_db_window(self, mode: str, record_audit: bool) -> Dict[str, Any]:
        rows = self.db.get_recent_telemetry(self.cfg.station_id, limit=25)
        if len(rows) < 25:
            raise RuntimeError("Insufficient telemetry rows in database for 25-hour feature window.")

        levels = [float(r["water_level_m"]) for r in rows]
        latest_ts_str = rows[-1]["recorded_at"]
        ref_time = datetime.strptime(latest_ts_str, "%Y-%m-%d %H:%M:%S")
        input_df = build_feature_vector(levels, ref_time)

        tail = rows[-12:]
        total = len(tail)
        history = [
            {
                "label": "Current" if i == total - 1 else f"{i - (total - 1)}h",
                "timestamp": r["recorded_at"],
                "water_level": round(float(r["water_level_m"]), 3),
            }
            for i, r in enumerate(tail)
        ]

        return self._run_inference(
            input_df=input_df,
            current_level=levels[-1],
            mode=mode,
            scenario_id=None,
            reference_timestamp=latest_ts_str,
            observed_history=history,
            record_audit=record_audit,
        )

    def predict_scenario(self, scenario_id: str) -> Dict[str, Any]:
        """Run inference on an exact historical scenario and attach real observed history."""
        if self.scenarios is None or self.dataset is None:
            raise RuntimeError("Scenario or telemetry dataset not loaded.")

        matches = self.scenarios[self.scenarios["Scenario"] == scenario_id]
        if matches.empty:
            raise KeyError(f"Unknown scenario_id: {scenario_id}")

        row = matches.iloc[0]
        ts = row[TIME_COL]
        current_level = float(row[WATER_LEVEL_COL])
        input_df = pd.DataFrame([row[FEATURE_COLUMNS]]).apply(pd.to_numeric, errors="coerce")

        idx_matches = self.dataset.index[self.dataset[TIME_COL] == ts].tolist()
        if idx_matches:
            history = extract_history_window(self.dataset, idx_matches[0], hours=12)
        else:
            history = [
                {
                    "label": "Current",
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "water_level": round(current_level, 3),
                }
            ]

        return self._run_inference(
            input_df=input_df,
            current_level=current_level,
            mode="historical_scenario",
            scenario_id=scenario_id,
            reference_timestamp=ts.strftime("%Y-%m-%d %H:%M:%S"),
            observed_history=history,
        )

    def get_latest_telemetry(self) -> Dict[str, Any]:
        """Return the latest SQL-persisted station observation and live model forecast."""
        if not self.is_ready:
            raise RuntimeError("AI models or dataset are not loaded.")
        return self._forecast_from_db_window(mode="latest_telemetry", record_audit=False)

    def list_scenarios(self) -> List[Dict[str, Any]]:
        """List historical flood scenarios with metadata and actual observed outcomes."""
        if self.scenarios is None:
            return []
        items: List[Dict[str, Any]] = []
        for _, row in self.scenarios.iterrows():
            sid = str(row["Scenario"])
            meta = _SCENARIO_META.get(
                sid,
                {"title": sid, "description": "Historical hydrological snapshot.", "expected_badge": "INFO"},
            )
            ts = row[TIME_COL]
            items.append(
                {
                    "scenario_id": sid,
                    "title": meta["title"],
                    "description": meta["description"],
                    "expected_badge": meta["expected_badge"],
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "water_level": round(float(row[WATER_LEVEL_COL]), 3),
                    "actual_change_1h": round(float(row.get("actual_change_1h", 0.0)), 3),
                    "actual_change_3h": round(float(row.get("actual_change_3h", 0.0)), 3),
                    "actual_target_1h": round(float(row["target_water_level_1h"]), 3),
                    "actual_target_3h": round(float(row["target_water_level_3h"]), 3),
                }
            )
        return items

    def _horizon_metrics(self, actual: pd.Series, predicted: pd.Series, model: Any, horizon: str) -> Dict[str, Any]:
        errors = np.abs(actual.to_numpy(dtype=float) - predicted.to_numpy(dtype=float))
        mae = float(mean_absolute_error(actual, predicted))
        rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
        r2 = float(r2_score(actual, predicted))

        top_features: List[Dict[str, Any]] = []
        if model is not None and hasattr(model, "feature_importances_"):
            ranked = sorted(
                zip(FEATURE_COLUMNS, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )[:8]
            top_features = [
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "importance_pct": round(float(imp) * 100.0, 2),
                }
                for feat, imp in ranked
            ]

        return {
            "horizon": horizon,
            "mae_meters": round(mae, 4),
            "rmse_meters": round(rmse, 4),
            "r2_score": round(r2, 4),
            "max_abs_error_meters": round(float(np.max(errors)), 4),
            "p95_abs_error_meters": round(float(np.percentile(errors, 95)), 4),
            "top_features": top_features,
        }

    def get_model_metrics(self) -> Dict[str, Any]:
        """Compute exact chronological test metrics and feature importances from saved test results."""
        if self._metrics_cache is not None:
            return self._metrics_cache
        if self.predictions_df is None or self.dataset is None:
            raise RuntimeError("Evaluation predictions or dataset not loaded.")

        m1 = self._horizon_metrics(
            self.predictions_df["actual_1h"],
            self.predictions_df["predicted_1h"],
            self.model_1h,
            "1-Hour Horizon",
        )
        m3 = self._horizon_metrics(
            self.predictions_df["actual_3h"],
            self.predictions_df["predicted_3h"],
            self.model_3h,
            "3-Hour Horizon",
        )

        self._metrics_cache = {
            "algorithm": "RandomForestRegressor (n_estimators=150, max_depth=20, chronological 80/20 split)",
            "feature_count": len(FEATURE_COLUMNS),
            "total_records": int(len(self.dataset)),
            "test_records": int(len(self.predictions_df)),
            "test_period_start": self.predictions_df["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            "test_period_end": self.predictions_df["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
            "model_1h": m1,
            "model_3h": m3,
        }
        return self._metrics_cache


service = FloodIntelligenceService()
