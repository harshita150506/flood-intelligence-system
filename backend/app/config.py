"""Application configuration and hydrological constants."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Tuple


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SQLITE_PATH = BASE_DIR / "data" / "flood_intelligence.db"


@dataclass(frozen=True)
class FloodThresholds:
    """Water-level risk thresholds (meters) for Polavaram station."""

    low: float = 18.0
    moderate: float = 20.0
    high: float = 22.0
    critical: float = 25.0
    rapid_rise_3h: float = 0.50
    surge_rise_3h: float = 1.00


@dataclass(frozen=True)
class Settings:
    """Central configuration for paths, database, CORS, and station metadata."""

    app_name: str = "Godavari Flood Intelligence System"
    app_version: str = "2.2.0"
    station_id: str = "polavaram"
    station_name: str = "Polavaram"
    basin_name: str = "Godavari Basin"
    base_dir: Path = BASE_DIR
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH}")
    model_1h_path: Path = BASE_DIR / "models" / "polavaram_model_1h.pkl"
    model_3h_path: Path = BASE_DIR / "models" / "polavaram_model_3h.pkl"
    dataset_path: Path = BASE_DIR / "data" / "processed" / "polavaram_final_ml_dataset.csv"
    scenarios_path: Path = BASE_DIR / "data" / "processed" / "flood_scenarios.csv"
    predictions_path: Path = BASE_DIR / "data" / "processed" / "model_predictions.csv"
    frontend_dir: Path = BASE_DIR / "frontend"
    cors_origins: Tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    )
    thresholds: FloodThresholds = FloodThresholds()


settings = Settings()
