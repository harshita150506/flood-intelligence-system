import pandas as pd
import numpy as np
from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "rwl_tele_hr_cwc_006_1991_2020.csv"
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_PATH = (
    PROCESSED_DIR
    / "godavari_water_levels_cleaned.csv"
)


# =========================================================
# DATASET COLUMN NAMES
# =========================================================

TIME_COLUMN = "Data Acquisition Time"

WATER_LEVEL_COLUMN = (
    "River Water Level Telemetry Hourly (meter)"
)


# =========================================================
# START CLEANING
# =========================================================

print("\n" + "=" * 65)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("DATA CLEANING AND PREPROCESSING")
print("=" * 65)


# Create processed directory if it does not exist
PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("\n[1/8] Loading raw dataset...")

df = pd.read_csv(RAW_DATA_PATH)

print(f"Original records: {len(df):,}")


# ---------------------------------------------------------
# CONVERT DATE AND TIME
# ---------------------------------------------------------

print("\n[2/8] Converting timestamps...")

df[TIME_COLUMN] = pd.to_datetime(
    df[TIME_COLUMN],
    dayfirst=True,
    errors="coerce"
)

invalid_dates = df[TIME_COLUMN].isna().sum()

print(f"Invalid timestamps: {invalid_dates:,}")


# Remove records with invalid timestamps
df = df.dropna(
    subset=[TIME_COLUMN]
)


# ---------------------------------------------------------
# REMOVE MISSING WATER LEVELS
# ---------------------------------------------------------

print("\n[3/8] Handling missing water levels...")

missing_levels = df[WATER_LEVEL_COLUMN].isna().sum()

print(f"Missing water-level values: {missing_levels:,}")

df = df.dropna(
    subset=[WATER_LEVEL_COLUMN]
)


# ---------------------------------------------------------
# REMOVE CLEARLY IMPOSSIBLE VALUES
# ---------------------------------------------------------

print("\n[4/8] Removing clearly invalid measurements...")

# Negative values can sometimes occur depending on the
# gauge reference, so we do NOT remove all negative values.

# However, a water level above 10,000 meters is physically
# impossible and clearly represents bad data.

invalid_high_values = (
    df[WATER_LEVEL_COLUMN] > 10000
).sum()

print(
    f"Clearly impossible values (>10,000m): "
    f"{invalid_high_values:,}"
)

df = df[
    df[WATER_LEVEL_COLUMN] <= 10000
]


# ---------------------------------------------------------
# SORT DATA
# ---------------------------------------------------------

print("\n[5/8] Sorting station records chronologically...")

df = df.sort_values(
    by=["Station", TIME_COLUMN]
)


# ---------------------------------------------------------
# STATION-WISE OUTLIER DETECTION
# ---------------------------------------------------------

print("\n[6/8] Detecting suspicious station-wise outliers...")

# Calculate station-wise first quartile
q1 = df.groupby("Station")[
    WATER_LEVEL_COLUMN
].transform(
    lambda x: x.quantile(0.25)
)

# Calculate station-wise third quartile
q3 = df.groupby("Station")[
    WATER_LEVEL_COLUMN
].transform(
    lambda x: x.quantile(0.75)
)

# Interquartile range
iqr = q3 - q1


# Define generous outlier boundaries
lower_bound = q1 - (3 * iqr)
upper_bound = q3 + (3 * iqr)


# Mark suspicious values
df["Is_Suspicious_Outlier"] = (
    (df[WATER_LEVEL_COLUMN] < lower_bound)
    |
    (df[WATER_LEVEL_COLUMN] > upper_bound)
)


suspicious_count = (
    df["Is_Suspicious_Outlier"].sum()
)

print(
    f"Suspicious values flagged: "
    f"{suspicious_count:,}"
)


# IMPORTANT:
# We keep suspicious values for now instead of deleting them.
# Some extreme values may correspond to genuine flood events.


# ---------------------------------------------------------
# ADD TIME FEATURES
# ---------------------------------------------------------

print("\n[7/8] Creating time-based features...")

df["Year"] = df[TIME_COLUMN].dt.year
df["Month"] = df[TIME_COLUMN].dt.month
df["Day"] = df[TIME_COLUMN].dt.day
df["Hour"] = df[TIME_COLUMN].dt.hour
df["DayOfWeek"] = df[TIME_COLUMN].dt.dayofweek


# Indian monsoon indicator
df["Is_Monsoon"] = df["Month"].isin(
    [6, 7, 8, 9]
).astype(int)


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

print("\n[8/8] Creating final dataset report...")

print("\nFINAL DATASET SUMMARY")

print(f"Cleaned records: {len(df):,}")

print(
    f"Unique stations: "
    f"{df['Station'].nunique()}"
)

print(
    f"Date range: "
    f"{df[TIME_COLUMN].min()} "
    f"to "
    f"{df[TIME_COLUMN].max()}"
)

print(
    f"Water level minimum: "
    f"{df[WATER_LEVEL_COLUMN].min():.3f} m"
)

print(
    f"Water level maximum: "
    f"{df[WATER_LEVEL_COLUMN].max():.3f} m"
)


# ---------------------------------------------------------
# SAVE CLEANED DATA
# ---------------------------------------------------------

print("\nSaving processed dataset...")

df.to_csv(
    OUTPUT_PATH,
    index=False
)


print(
    f"\nCleaned dataset saved successfully!"
)

print(
    f"Location: {OUTPUT_PATH}"
)


print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED SUCCESSFULLY")
print("=" * 65)