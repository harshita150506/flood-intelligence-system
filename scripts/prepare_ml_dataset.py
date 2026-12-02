import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("FINAL ML DATASET PREPARATION")
print("=" * 75)

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "polavaram_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "polavaram_final_ml_dataset.csv"
)

TIME_COLUMN = "Data Acquisition Time"
WATER_LEVEL_COLUMN = "River Water Level Telemetry Hourly (meter)"

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n[1/7] Loading engineered dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Records loaded: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

# Convert timestamp
df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

# Sort chronologically
df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

# ============================================================
# 3. ANALYZE TIMESTAMP INTERVALS
# ============================================================

print("\n[2/7] Analyzing timestamp intervals...")

df["time_difference_hours"] = (
    df[TIME_COLUMN]
    .diff()
    .dt.total_seconds()
    / 3600
)

time_intervals = df["time_difference_hours"].dropna()

median_interval = time_intervals.median()
minimum_interval = time_intervals.min()
maximum_interval = time_intervals.max()

print(f"Median interval between records: {median_interval:.2f} hours")
print(f"Minimum interval between records: {minimum_interval:.2f} hours")
print(f"Maximum interval between records: {maximum_interval:.2f} hours")

# Identify gaps larger than 2 times the typical interval
gap_threshold = median_interval * 2

data_gaps = df[
    df["time_difference_hours"] > gap_threshold
]

print(f"Potential data gaps detected: {len(data_gaps):,}")

# ============================================================
# 4. REMOVE DUPLICATE TIME FEATURES
# ============================================================

print("\n[3/7] Removing duplicate and unnecessary features...")

# These lowercase columns duplicate information already present
duplicate_columns = [
    "year",
    "month",
    "day",
    "hour",
    "day_of_week",
    "is_monsoon"
]

columns_to_remove = [
    column
    for column in duplicate_columns
    if column in df.columns
]

if columns_to_remove:
    df = df.drop(columns=columns_to_remove)

print("Duplicate features removed:")

for column in columns_to_remove:
    print(f"- {column}")

# ============================================================
# 5. SELECT ML FEATURES
# ============================================================

print("\n[4/7] Selecting model features...")

# Core features available at prediction time
feature_columns = [
    # Current water level
    WATER_LEVEL_COLUMN,

    # Existing time features
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "Is_Monsoon",

    # Historical water levels
    "water_level_lag_1h",
    "water_level_lag_3h",
    "water_level_lag_6h",
    "water_level_lag_12h",
    "water_level_lag_24h",

    # Water-level change features
    "water_level_change_1h",
    "water_level_change_3h",
    "water_level_change_6h",
    "water_level_change_12h",
    "water_level_change_24h",

    # Rolling averages
    "rolling_mean_3h",
    "rolling_mean_6h",
    "rolling_mean_12h",
    "rolling_mean_24h",

    # Rolling variation
    "rolling_std_3h",
    "rolling_std_6h",
    "rolling_std_12h",
    "rolling_std_24h",

    # Rolling maximums
    "rolling_max_3h",
    "rolling_max_6h",
    "rolling_max_12h",
    "rolling_max_24h"
]

# Keep only columns that actually exist
feature_columns = [
    column
    for column in feature_columns
    if column in df.columns
]

print(f"Total ML input features selected: {len(feature_columns)}")

# ============================================================
# 6. CREATE FINAL DATASET
# ============================================================

print("\n[5/7] Creating final ML dataset...")

target_columns = [
    "target_water_level_1h",
    "target_water_level_3h"
]

# Retain timestamp for chronological train/test splitting
final_columns = (
    [TIME_COLUMN]
    + feature_columns
    + target_columns
)

final_df = df[final_columns].copy()

# ============================================================
# 7. FINAL VALIDATION
# ============================================================

print("\n[6/7] Validating final ML dataset...")

missing_values = final_df.isnull().sum().sum()

duplicate_rows = final_df.duplicated().sum()

print(f"Missing values: {missing_values:,}")
print(f"Duplicate rows: {duplicate_rows:,}")

# Remove any remaining incomplete rows if necessary
final_df = final_df.dropna().reset_index(drop=True)

print(f"Final records after validation: {len(final_df):,}")

# ============================================================
# SAVE DATASET
# ============================================================

print("\n[7/7] Saving final ML dataset...")

final_df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 75)
print("FINAL ML DATASET SUMMARY")
print("=" * 75)

print(f"Final records: {len(final_df):,}")
print(f"ML input features: {len(feature_columns)}")
print(f"Prediction targets: {len(target_columns)}")

print("\nPrediction targets:")

for target in target_columns:
    print(f"- {target}")

print("\nSelected ML features:")

for index, feature in enumerate(feature_columns, start=1):
    print(f"{index}. {feature}")

print("\nDataset saved successfully!")
print(f"Location: {OUTPUT_FILE}")

print("\n" + "=" * 75)
print("ML DATASET PREPARATION COMPLETED SUCCESSFULLY")
print("=" * 75)