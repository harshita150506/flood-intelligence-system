import pandas as pd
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

print("\n" + "=" * 70)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("STATION-LEVEL DATA ANALYSIS")
print("=" * 70)

print("\nLoading cleaned dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[TIME_COLUMN]
)


# =========================================================
# CALCULATE STATION STATISTICS
# =========================================================

print("\nAnalyzing monitoring stations...\n")


station_stats = (
    df.groupby("Station")
    .agg(
        Records=(WATER_LEVEL_COLUMN, "count"),

        Start_Date=(
            TIME_COLUMN,
            "min"
        ),

        End_Date=(
            TIME_COLUMN,
            "max"
        ),

        Minimum_Level=(
            WATER_LEVEL_COLUMN,
            "min"
        ),

        Maximum_Level=(
            WATER_LEVEL_COLUMN,
            "max"
        ),

        Average_Level=(
            WATER_LEVEL_COLUMN,
            "mean"
        ),

        Std_Deviation=(
            WATER_LEVEL_COLUMN,
            "std"
        ),

        Unique_Levels=(
            WATER_LEVEL_COLUMN,
            "nunique"
        )
    )
    .reset_index()
)


# =========================================================
# ADD DATA QUALITY SCORE
# =========================================================

# Higher number of records = better
# Higher variation = more useful for prediction

station_stats["Quality_Score"] = (
    station_stats["Records"].rank(
        pct=True
    ) * 50
    +
    station_stats["Unique_Levels"].rank(
        pct=True
    ) * 30
    +
    station_stats["Std_Deviation"].rank(
        pct=True
    ) * 20
)


# =========================================================
# SORT STATIONS
# =========================================================

station_stats = station_stats.sort_values(
    by="Quality_Score",
    ascending=False
)


# =========================================================
# DISPLAY TOP STATIONS
# =========================================================

print("=" * 70)
print("TOP 15 STATIONS FOR ML DEVELOPMENT")
print("=" * 70)

display_columns = [

    "Station",
    "Records",
    "Start_Date",
    "End_Date",
    "Minimum_Level",
    "Maximum_Level",
    "Std_Deviation",
    "Unique_Levels",
    "Quality_Score"
]

print(
    station_stats[
        display_columns
    ]
    .head(15)
    .to_string(index=False)
)


# =========================================================
# DATA COVERAGE
# =========================================================

print("\n" + "=" * 70)
print("DATA COVERAGE SUMMARY")
print("=" * 70)

print(
    f"\nTotal Stations: "
    f"{station_stats.shape[0]}"
)

print(
    f"Stations with more than 10,000 records: "
    f"{(station_stats['Records'] > 10000).sum()}"
)

print(
    f"Stations with more than 50,000 records: "
    f"{(station_stats['Records'] > 50000).sum()}"
)


# =========================================================
# SAVE STATION REPORT
# =========================================================

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "station_analysis.csv"
)

station_stats.to_csv(
    OUTPUT_PATH,
    index=False
)


print(
    "\nStation analysis saved successfully!"
)

print(
    f"Location: {OUTPUT_PATH}"
)


print("\n" + "=" * 70)
print("STATION ANALYSIS COMPLETED")
print("=" * 70)