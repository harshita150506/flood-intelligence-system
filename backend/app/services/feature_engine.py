"""Hydrological time-series feature engineering matching training pipeline parity."""

from datetime import datetime, timedelta
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd


WATER_LEVEL_COL = "River Water Level Telemetry Hourly (meter)"
TIME_COL = "Data Acquisition Time"

FEATURE_COLUMNS: List[str] = [
    WATER_LEVEL_COL,
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "Is_Monsoon",
    "water_level_lag_1h",
    "water_level_lag_3h",
    "water_level_lag_6h",
    "water_level_lag_12h",
    "water_level_lag_24h",
    "water_level_change_1h",
    "water_level_change_3h",
    "water_level_change_6h",
    "water_level_change_12h",
    "water_level_change_24h",
    "rolling_mean_3h",
    "rolling_mean_6h",
    "rolling_mean_12h",
    "rolling_mean_24h",
    "rolling_std_3h",
    "rolling_std_6h",
    "rolling_std_12h",
    "rolling_std_24h",
    "rolling_max_3h",
    "rolling_max_6h",
    "rolling_max_12h",
    "rolling_max_24h",
]

FEATURE_LABELS: Dict[str, str] = {
    WATER_LEVEL_COL: "Current Water Level (m)",
    "water_level_lag_1h": "Water Level (t-1h)",
    "water_level_lag_3h": "Water Level (t-3h)",
    "water_level_lag_6h": "Water Level (t-6h)",
    "water_level_lag_12h": "Water Level (t-12h)",
    "water_level_lag_24h": "Water Level (t-24h)",
    "water_level_change_1h": "1h Delta (m)",
    "water_level_change_3h": "3h Delta (m)",
    "water_level_change_6h": "6h Delta (m)",
    "water_level_change_12h": "12h Delta (m)",
    "water_level_change_24h": "24h Delta (m)",
    "rolling_mean_3h": "3h Rolling Mean (m)",
    "rolling_mean_6h": "6h Rolling Mean (m)",
    "rolling_mean_12h": "12h Rolling Mean (m)",
    "rolling_mean_24h": "24h Rolling Mean (m)",
    "rolling_std_3h": "3h Volatility (Std)",
    "rolling_std_6h": "6h Volatility (Std)",
    "rolling_std_12h": "12h Volatility (Std)",
    "rolling_std_24h": "24h Volatility (Std)",
    "rolling_max_3h": "3h Rolling Peak (m)",
    "rolling_max_6h": "6h Rolling Peak (m)",
    "rolling_max_12h": "12h Rolling Peak (m)",
    "rolling_max_24h": "24h Rolling Peak (m)",
    "Is_Monsoon": "Monsoon Season Flag",
    "Year": "Year",
    "Month": "Month",
    "Day": "Day",
    "Hour": "Hour",
    "DayOfWeek": "Day of Week",
}


def build_feature_vector(
    hourly_levels: Sequence[float],
    timestamp: datetime,
    is_monsoon: bool = None,
) -> pd.DataFrame:
    """Build a 1-row DataFrame of all 29 features from >=25 chronological hourly readings.

    The final element ``hourly_levels[-1]`` represents the current reading at ``timestamp``,
    and ``hourly_levels[-1 - k]`` represents the reading ``k`` hours earlier.
    Rolling statistics use ``t-1 .. t-w`` (shifted by 1h) to match training feature parity.
    """
    if len(hourly_levels) < 25:
        raise ValueError("At least 25 chronological hourly water-level readings are required.")

    levels = [float(v) for v in hourly_levels[-25:]]
    current = levels[-1]
    prior = levels[:-1]  # 24 prior hours: index -1 is t-1h, index -24 is t-24h

    monsoon_flag = int(timestamp.month in (6, 7, 8, 9)) if is_monsoon is None else int(is_monsoon)

    row: Dict[str, float] = {
        WATER_LEVEL_COL: current,
        "Year": float(timestamp.year),
        "Month": float(timestamp.month),
        "Day": float(timestamp.day),
        "Hour": float(timestamp.hour),
        "DayOfWeek": float(timestamp.weekday()),
        "Is_Monsoon": float(monsoon_flag),
    }

    for lag in (1, 3, 6, 12, 24):
        lag_val = levels[-1 - lag]
        row[f"water_level_lag_{lag}h"] = lag_val
        row[f"water_level_change_{lag}h"] = current - lag_val

    for window in (3, 6, 12, 24):
        window_slice = np.array(prior[-window:], dtype=float)
        row[f"rolling_mean_{window}h"] = float(np.mean(window_slice))
        row[f"rolling_std_{window}h"] = float(np.std(window_slice, ddof=1))
        row[f"rolling_max_{window}h"] = float(np.max(window_slice))

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def synthesize_recent_series(
    water_level: float,
    trend_rate_per_hour: float = 0.0,
    hours: int = 25,
) -> List[float]:
    """Generate a physically consistent 25-hour telemetry trajectory ending at ``water_level``.

    Instead of mutating a single scalar on an unrelated historical row, this builds
    a smooth hourly trajectory consistent with the input level and trend rate so all
    lag, delta, and rolling features remain coherent.
    """
    series: List[float] = []
    for offset in range(hours - 1, -1, -1):
        # Taper older offsets gently so long-window levels stay non-negative and realistic
        effective_offset = offset if offset <= 6 else 6 + (offset - 6) * 0.6
        val = max(0.5, water_level - trend_rate_per_hour * effective_offset)
        series.append(round(float(val), 4))
    series[-1] = round(float(water_level), 4)
    return series


def resolve_reference_timestamp(
    water_level: float,
    is_monsoon: bool = None,
) -> datetime:
    """Pick a representative reference timestamp aligned with season context."""
    use_monsoon = is_monsoon if is_monsoon is not None else (water_level >= 16.0)
    if use_monsoon:
        return datetime(2020, 8, 17, 8, 30, 0)
    return datetime(2020, 12, 31, 10, 30, 0)


def extract_history_window(
    df: pd.DataFrame,
    end_idx: int,
    hours: int = 12,
) -> List[Dict[str, object]]:
    """Slice up to ``hours`` chronological observed points ending at ``end_idx``."""
    start_idx = max(0, end_idx - hours + 1)
    subset = df.iloc[start_idx : end_idx + 1]
    total = len(subset)
    points: List[Dict[str, object]] = []
    for i, (_, row) in enumerate(subset.iterrows()):
        rel_hours = i - (total - 1)
        label = "Current" if rel_hours == 0 else f"{rel_hours}h"
        ts = row[TIME_COL]
        ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
        points.append(
            {
                "label": label,
                "timestamp": ts_str,
                "water_level": round(float(row[WATER_LEVEL_COL]), 3),
            }
        )
    return points


def build_synthetic_history_window(
    series: Sequence[float],
    ref_time: datetime,
    hours: int = 12,
) -> List[Dict[str, object]]:
    """Create a 12-hour history window from a synthesized telemetry series."""
    tail = list(series[-hours:])
    total = len(tail)
    points: List[Dict[str, object]] = []
    for i, val in enumerate(tail):
        rel_hours = i - (total - 1)
        label = "Current" if rel_hours == 0 else f"{rel_hours}h"
        ts = ref_time + timedelta(hours=rel_hours)
        points.append(
            {
                "label": label,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "water_level": round(float(val), 3),
            }
        )
    return points
