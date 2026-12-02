import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "rwl_tele_hr_cwc_006_1991_2020.csv"
)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

print("\n" + "=" * 60)
print("GODAVARI RIVER WATER LEVEL DATA ANALYSIS")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)


# -------------------------------------------------
# BASIC INFORMATION
# -------------------------------------------------

print("\n--- DATASET SHAPE ---")

print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")


print("\n--- COLUMN NAMES ---")

for column in df.columns:
    print(f"- {column}")


# -------------------------------------------------
# DATA TYPES
# -------------------------------------------------

print("\n--- DATA TYPES ---")

print(df.dtypes)


# -------------------------------------------------
# MISSING VALUES
# -------------------------------------------------

print("\n--- MISSING VALUES ---")

missing_values = df.isnull().sum()

print(
    missing_values[
        missing_values > 0
    ].sort_values(ascending=False)
)


# -------------------------------------------------
# UNIQUE STATIONS
# -------------------------------------------------

print("\n--- MONITORING STATIONS ---")

print(f"Total unique stations: {df['Station'].nunique()}")

print("\nStations:")

for station in sorted(df["Station"].dropna().unique()):
    print(f"- {station}")


# -------------------------------------------------
# STATES
# -------------------------------------------------

print("\n--- STATES COVERED ---")

print(df["State"].value_counts())


# -------------------------------------------------
# RIVER WATER LEVEL ANALYSIS
# -------------------------------------------------

water_level_column = (
    "River Water Level Telemetry Hourly (meter)"
)

print("\n--- WATER LEVEL STATISTICS ---")

print(
    df[water_level_column].describe()
)


# -------------------------------------------------
# DATE RANGE
# -------------------------------------------------

print("\n--- DATE RANGE ---")

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"],
    dayfirst=True,
    errors="coerce"
)

print(f"Earliest record: {df['Data Acquisition Time'].min()}")
print(f"Latest record: {df['Data Acquisition Time'].max()}")


# -------------------------------------------------
# DUPLICATE RECORDS
# -------------------------------------------------

print("\n--- DUPLICATE RECORDS ---")

duplicate_count = df.duplicated().sum()

print(f"Total duplicate rows: {duplicate_count:,}")


# -------------------------------------------------
# SAMPLE DATA
# -------------------------------------------------

print("\n--- SAMPLE RECORDS ---")

print(df.head())


print("\n" + "=" * 60)
print("DATA EXPLORATION COMPLETED SUCCESSFULLY")
print("=" * 60)