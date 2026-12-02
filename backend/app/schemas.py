"""Pydantic v2 request and response schemas."""

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class FloodPredictRequest(BaseModel):
    """Input payload for 1-hour and 3-hour flood level prediction."""

    water_level: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=60.0,
        description="Current river water level in meters (0.0 - 60.0).",
    )
    trend_rate_per_hour: float = Field(
        default=0.0,
        ge=-3.0,
        le=3.0,
        description="Optional recent hourly rate of change (m/hr) used when recent_levels is not provided.",
    )
    is_monsoon: Optional[bool] = Field(
        default=None,
        description="Optional monsoon season flag (Jun-Sep). Auto-inferred from level/context if omitted.",
    )
    recent_levels: Optional[List[float]] = Field(
        default=None,
        min_length=25,
        max_length=48,
        description="Optional chronological hourly readings ending at the current level (at least 25 values for exact 24h lag/rolling features).",
    )
    scenario_id: Optional[Literal["NORMAL", "RAPID_RISE", "HIGH_WATER", "EXTREME"]] = Field(
        default=None,
        description="Optional historical scenario identifier from /api/scenarios.",
    )

    @field_validator("water_level")
    @classmethod
    def validate_finite_level(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("water_level must be a finite number.")
        return value

    @field_validator("recent_levels")
    @classmethod
    def validate_recent_levels(cls, values: Optional[List[float]]) -> Optional[List[float]]:
        if values is None:
            return None
        for val in values:
            if not math.isfinite(val) or val < 0.0 or val > 60.0:
                raise ValueError("All recent_levels must be finite values between 0.0 and 60.0 meters.")
        return values


class TelemetryIngestRequest(BaseModel):
    """Payload to ingest a new hourly station reading into SQL storage and run forecast."""

    station_id: str = Field(default="polavaram", min_length=1, max_length=64)
    water_level: float = Field(ge=0.0, le=60.0, description="Observed telemetry reading in meters.")
    recorded_at: Optional[str] = Field(
        default=None,
        description="Optional ISO-like timestamp 'YYYY-MM-DD HH:MM:SS'. Defaults to +1 hour after latest DB reading.",
    )

    @field_validator("water_level")
    @classmethod
    def validate_finite_ingest_level(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("water_level must be a finite number.")
        return value


class HistoryPoint(BaseModel):
    label: str
    timestamp: Optional[str] = None
    water_level: float


class FeatureDriver(BaseModel):
    feature: str
    label: str
    value: float
    importance: float


class FloodPredictResponse(BaseModel):
    station: str
    basin: str
    mode: str
    scenario_id: Optional[str] = None
    reference_timestamp: str
    current_water_level: float
    predicted_water_level_1h: float
    predicted_water_level_3h: float
    expected_change_1h: float
    expected_change_3h: float
    water_level_trend: str
    flood_risk_level: str
    alert_status: str
    response_priority: str
    recommended_actions: List[str]
    observed_history: List[HistoryPoint]
    top_drivers: List[FeatureDriver]
    thresholds: Dict[str, float]
    inference_ms: float


class TelemetryIngestResponse(BaseModel):
    ingested: bool
    duplicate: bool
    station_id: str
    recorded_at: str
    total_station_readings: int
    forecast: FloodPredictResponse


class ScenarioSummary(BaseModel):
    scenario_id: str
    title: str
    description: str
    timestamp: str
    water_level: float
    actual_change_1h: float
    actual_change_3h: float
    actual_target_1h: float
    actual_target_3h: float
    expected_badge: str


class ModelHorizonMetrics(BaseModel):
    horizon: str
    mae_meters: float
    rmse_meters: float
    r2_score: float
    max_abs_error_meters: float
    p95_abs_error_meters: float
    top_features: List[Dict[str, Any]]


class ModelMetricsResponse(BaseModel):
    algorithm: str
    feature_count: int
    total_records: int
    test_records: int
    test_period_start: str
    test_period_end: str
    model_1h: ModelHorizonMetrics
    model_3h: ModelHorizonMetrics
