import pandas as pd
import matplotlib.pyplot as plt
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

OUTPUT_DIR = BASE_DIR / "data" / "visualizations"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# CONFIGURATION
# =========================================================

STATION_NAME = "Polavaram site"

TIME_COLUMN = "Data Acquisition Time"

WATER_LEVEL_COLUMN = (
    "River Water Level Telemetry Hourly (meter)"
)


# =========================================================
# LOAD DATA
# =========================================================

print("\n" + "=" * 70)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print(f"VISUALIZING: {STATION_NAME}")
print("=" * 70)

print("\nLoading data...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[TIME_COLUMN]
)


# =========================================================
# FILTER STATION
# =========================================================

station_df = df[
    df["Station"] == STATION_NAME
].copy()

station_df = station_df.sort_values(
    by=TIME_COLUMN
)

print(
    f"\nTotal records for {STATION_NAME}: "
    f"{len(station_df):,}"
)


# =========================================================
# CALCULATE WATER LEVEL CHANGES
# =========================================================

station_df["Level_Change"] = (
    station_df[WATER_LEVEL_COLUMN]
    .diff()
)


# =========================================================
# PLOT 1: WATER LEVEL OVER TIME
# =========================================================

print("\nCreating water-level time series graph...")

plt.figure(figsize=(14, 6))

plt.plot(
    station_df[TIME_COLUMN],
    station_df[WATER_LEVEL_COLUMN],
    linewidth=0.8
)

plt.title(
    f"Water Level Over Time - {STATION_NAME}"
)

plt.xlabel("Date")

plt.ylabel("Water Level (meters)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "polavaram_water_level_timeseries.png",
    dpi=150
)

plt.close()


# =========================================================
# PLOT 2: WATER LEVEL DISTRIBUTION
# =========================================================

print("Creating water-level distribution graph...")

plt.figure(figsize=(10, 6))

plt.hist(
    station_df[WATER_LEVEL_COLUMN],
    bins=50,
    edgecolor="black"
)

plt.title(
    f"Water Level Distribution - {STATION_NAME}"
)

plt.xlabel("Water Level (meters)")

plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "polavaram_water_level_distribution.png",
    dpi=150
)

plt.close()


# =========================================================
# PLOT 3: HOURLY WATER LEVEL CHANGE
# =========================================================

print("Creating water-level change graph...")

plt.figure(figsize=(14, 6))

plt.plot(
    station_df[TIME_COLUMN],
    station_df["Level_Change"],
    linewidth=0.8
)

plt.title(
    f"Consecutive Water-Level Changes - {STATION_NAME}"
)

plt.xlabel("Date")

plt.ylabel("Change in Water Level (meters)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "polavaram_water_level_changes.png",
    dpi=150
)

plt.close()


# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("VISUALIZATION SUMMARY")
print("=" * 70)

print(
    f"Minimum Level: "
    f"{station_df[WATER_LEVEL_COLUMN].min():.3f} m"
)

print(
    f"Maximum Level: "
    f"{station_df[WATER_LEVEL_COLUMN].max():.3f} m"
)

print(
    f"Average Level: "
    f"{station_df[WATER_LEVEL_COLUMN].mean():.3f} m"
)

print(
    f"Standard Deviation: "
    f"{station_df[WATER_LEVEL_COLUMN].std():.3f} m"
)

print("\nGraphs saved in:")

print(OUTPUT_DIR)

print("\nVisualization completed successfully!")