import pandas as pd
import numpy as np
from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "godavari_water_levels_cleaned.csv"
)


# =========================================================
# COLUMN NAMES
# =========================================================

TIME_COLUMN = "Data Acquisition Time"

WATER_LEVEL_COLUMN = (
    "River Water Level Telemetry Hourly (meter)"
)


# =========================================================
# LOAD DATA
# =========================================================

print("\n" + "=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("STATION DATA VALIDATION")
print("=" * 75)

print("\nLoading cleaned dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[TIME_COLUMN]
)

df = df.sort_values(
    by=["Station", TIME_COLUMN]
)


# =========================================================
# CALCULATE HOURLY CHANGES
# =========================================================

print("\nCalculating consecutive water-level changes...")

df["Previous_Level"] = (
    df.groupby("Station")[WATER_LEVEL_COLUMN]
    .shift(1)
)

df["Previous_Time"] = (
    df.groupby("Station")[TIME_COLUMN]
    .shift(1)
)


# Time difference between consecutive records

df["Time_Difference_Hours"] = (
    (
        df[TIME_COLUMN]
        - df["Previous_Time"]
    )
    .dt.total_seconds()
    / 3600
)


# Water-level change

df["Level_Change"] = (
    df[WATER_LEVEL_COLUMN]
    - df["Previous_Level"]
)


df["Absolute_Level_Change"] = (
    df["Level_Change"].abs()
)


# =========================================================
# VALID CONSECUTIVE READINGS
# =========================================================

# We only compare readings that are reasonably close
# in time (within 3 hours).

consecutive_df = df[
    df["Time_Difference_Hours"] <= 3
].copy()


# =========================================================
# STATION-WISE CHANGE STATISTICS
# =========================================================

station_validation = (
    consecutive_df.groupby("Station")
    .agg(
        Records=(
            WATER_LEVEL_COLUMN,
            "count"
        ),

        Average_Change=(
            "Absolute_Level_Change",
            "mean"
        ),

        Median_Change=(
            "Absolute_Level_Change",
            "median"
        ),

        Maximum_Change=(
            "Absolute_Level_Change",
            "max"
        ),

        Std_Change=(
            "Absolute_Level_Change",
            "std"
        )
    )
    .reset_index()
)


# =========================================================
# CALCULATE STABILITY SCORE
# =========================================================

# Stations with lower typical hourly changes are generally
# more stable and reliable for time-series modelling.

station_validation["Stability_Score"] = (
    1 /
    (
        1
        + station_validation["Median_Change"]
    )
)


station_validation = station_validation.sort_values(
    by=[
        "Records",
        "Stability_Score"
    ],
    ascending=[
        False,
        False
    ]
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 75)
print("STATION DATA VALIDATION RESULTS")
print("=" * 75)

print(
    station_validation
    .head(20)
    .to_string(
        index=False
    )
)


# =========================================================
# SAVE VALIDATION REPORT
# =========================================================

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "station_validation.csv"
)


station_validation.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\nValidation report saved successfully!")

print(f"Location: {OUTPUT_PATH}")


print("\n" + "=" * 75)
print("STATION VALIDATION COMPLETED")
print("=" * 75)