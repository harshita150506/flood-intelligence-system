import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("ADVANCED ANOMALY CLEANING - POLAVARAM STATION")
print("=" * 75)

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "godavari_water_levels_cleaned.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "polavaram_ml_ready.csv"
)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[1/7] Loading cleaned Godavari dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Total records loaded: {len(df):,}")

# ============================================================
# 3. FILTER POLAVARAM STATION
# ============================================================

print("\n[2/7] Filtering Polavaram station...")

station_name = "Polavaram site"

df = df[df["Station"] == station_name].copy()

print(f"Records for {station_name}: {len(df):,}")

# ============================================================
# 4. PREPARE TIME SERIES
# ============================================================

print("\n[3/7] Preparing chronological time series...")

TIME_COLUMN = "Data Acquisition Time"
WATER_LEVEL_COLUMN = "River Water Level Telemetry Hourly (meter)"

df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

# Remove missing values
missing_before = df[WATER_LEVEL_COLUMN].isna().sum()

df = df.dropna(subset=[WATER_LEVEL_COLUMN]).copy()

print(f"Missing values removed: {missing_before}")

# ============================================================
# 5. DETECT EXTREME VALUES
# ============================================================

print("\n[4/7] Detecting extreme water-level measurements...")

# Calculate percentile limits
lower_limit = df[WATER_LEVEL_COLUMN].quantile(0.01)
upper_limit = df[WATER_LEVEL_COLUMN].quantile(0.99)

print(f"1st percentile: {lower_limit:.3f} m")
print(f"99th percentile: {upper_limit:.3f} m")

# Calculate consecutive changes
df["water_level_change"] = (
    df[WATER_LEVEL_COLUMN].diff()
)

# ============================================================
# 6. IDENTIFY ANOMALIES
# ============================================================

print("\n[5/7] Identifying suspicious measurements...")

# Absolute change between consecutive records
df["absolute_change"] = df["water_level_change"].abs()

# Use robust statistics to identify unusual jumps
median_change = df["absolute_change"].median()

mad = np.median(
    np.abs(df["absolute_change"].dropna() - median_change)
)

# Protect against division by zero
if mad == 0:
    mad = 0.001

robust_threshold = median_change + (10 * mad)

print(f"Median consecutive change: {median_change:.4f} m")
print(f"Robust anomaly threshold: {robust_threshold:.4f} m")

# Identify suspicious records

df["is_extreme_value"] = (
    df[WATER_LEVEL_COLUMN] > upper_limit * 3
)

df["is_sudden_jump"] = (
    df["absolute_change"] > robust_threshold
)

df["is_anomaly"] = (
    df["is_extreme_value"]
    | df["is_sudden_jump"]
)

anomaly_count = df["is_anomaly"].sum()

print(f"Suspicious measurements detected: {anomaly_count:,}")

# ============================================================
# 7. CLEAN ANOMALIES
# ============================================================

print("\n[6/7] Cleaning anomalous measurements...")

# Replace anomalies with NaN
df.loc[
    df["is_anomaly"],
    WATER_LEVEL_COLUMN
] = np.nan

# Interpolate missing/anomalous values based on time
df[WATER_LEVEL_COLUMN] = (
    df[WATER_LEVEL_COLUMN]
    .interpolate(method="linear")
    .bfill()
    .ffill()
)

# Remove temporary columns
df = df.drop(
    columns=[
        "water_level_change",
        "absolute_change",
        "is_extreme_value",
        "is_sudden_jump",
        "is_anomaly"
    ]
)

# ============================================================
# SAVE ML-READY DATASET
# ============================================================

print("\n[7/7] Saving ML-ready dataset...")

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 75)
print("POLAVARAM DATA CLEANING SUMMARY")
print("=" * 75)

print(f"Original station records: {len(df):,}")
print(f"Anomalies corrected: {anomaly_count:,}")
print(
    f"Final water level minimum: "
    f"{df[WATER_LEVEL_COLUMN].min():.3f} m"
)
print(
    f"Final water level maximum: "
    f"{df[WATER_LEVEL_COLUMN].max():.3f} m"
)
print(
    f"Final average water level: "
    f"{df[WATER_LEVEL_COLUMN].mean():.3f} m"
)

print("\nML-ready dataset saved at:")
print(OUTPUT_FILE)

print("\n" + "=" * 75)
print("ADVANCED ANOMALY CLEANING COMPLETED SUCCESSFULLY")
print("=" * 75)