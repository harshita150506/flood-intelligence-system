import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("FEATURE ENGINEERING - POLAVARAM STATION")
print("=" * 75)

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "polavaram_ml_ready.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "polavaram_features.csv"
)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[1/7] Loading ML-ready dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Records loaded: {len(df):,}")

TIME_COLUMN = "Data Acquisition Time"
WATER_LEVEL_COLUMN = "River Water Level Telemetry Hourly (meter)"

# Convert timestamp to datetime
df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

# Sort chronologically
df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

# ============================================================
# 3. TIME-BASED FEATURES
# ============================================================

print("\n[2/7] Creating time-based features...")

df["hour"] = df[TIME_COLUMN].dt.hour
df["day"] = df[TIME_COLUMN].dt.day
df["month"] = df[TIME_COLUMN].dt.month
df["day_of_week"] = df[TIME_COLUMN].dt.dayofweek
df["year"] = df[TIME_COLUMN].dt.year

# Monsoon season indicator
df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype(int)

# ============================================================
# 4. LAG FEATURES
# ============================================================

print("\n[3/7] Creating historical water-level features...")

for lag in [1, 3, 6, 12, 24]:
    df[f"water_level_lag_{lag}h"] = (
        df[WATER_LEVEL_COLUMN].shift(lag)
    )

# ============================================================
# 5. WATER-LEVEL CHANGE FEATURES
# ============================================================

print("\n[4/7] Creating water-level change features...")

for lag in [1, 3, 6, 12, 24]:
    df[f"water_level_change_{lag}h"] = (
        df[WATER_LEVEL_COLUMN]
        - df[WATER_LEVEL_COLUMN].shift(lag)
    )

# ============================================================
# 6. ROLLING FEATURES
# ============================================================

print("\n[5/7] Creating rolling statistical features...")

for window in [3, 6, 12, 24]:
    
    df[f"rolling_mean_{window}h"] = (
        df[WATER_LEVEL_COLUMN]
        .shift(1)
        .rolling(window=window)
        .mean()
    )

    df[f"rolling_std_{window}h"] = (
        df[WATER_LEVEL_COLUMN]
        .shift(1)
        .rolling(window=window)
        .std()
    )

    df[f"rolling_max_{window}h"] = (
        df[WATER_LEVEL_COLUMN]
        .shift(1)
        .rolling(window=window)
        .max()
    )

# ============================================================
# 7. CREATE PREDICTION TARGET
# ============================================================

print("\n[6/7] Creating flood prediction targets...")

# Predict water level 1 hour into the future
df["target_water_level_1h"] = (
    df[WATER_LEVEL_COLUMN].shift(-1)
)

# Predict water level 3 hours into the future
df["target_water_level_3h"] = (
    df[WATER_LEVEL_COLUMN].shift(-3)
)

# ============================================================
# 8. CLEAN FINAL DATASET
# ============================================================

print("\n[7/7] Preparing final ML dataset...")

original_count = len(df)

# Remove rows containing NaN values created by lag/rolling/target features
df = df.dropna().reset_index(drop=True)

removed_rows = original_count - len(df)

print(f"Rows removed due to feature creation: {removed_rows:,}")
print(f"Final ML-ready records: {len(df):,}")

# ============================================================
# SAVE DATASET
# ============================================================

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 75)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 75)

print(f"Total features created: {len(df.columns)}")

print("\nFeature columns:")

for column in df.columns:
    print(f"- {column}")

print("\nDataset saved successfully!")
print(f"Location: {OUTPUT_FILE}")

print("\n" + "=" * 75)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 75)