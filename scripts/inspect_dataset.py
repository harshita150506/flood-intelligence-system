import pandas as pd
from pathlib import Path


# ==========================================
# POLAVARAM DATASET INSPECTION SCRIPT
# ==========================================

# Get the project root directory
#
# Project structure:
#
# flood-intelligence-system/
# ├── data/
# │   └── processed/
# │       └── polavaram_final_ml_dataset.csv
# │
# └── scripts/
#     └── inspect_dataset.py
#

PROJECT_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# DATASET PATH
# ==========================================

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "polavaram_final_ml_dataset.csv"
)


# ==========================================
# START INSPECTION
# ==========================================

print("\n" + "=" * 60)
print("POLAVARAM ML DATASET INSPECTION")
print("=" * 60)


# ==========================================
# CHECK FILE EXISTS
# ==========================================

print("\nDataset Path:")
print(DATA_PATH)

if not DATA_PATH.exists():
    print("\nERROR: Dataset file not found!")
    print("Please check the dataset path.")
    print(f"\nLooking for:\n{DATA_PATH}")
    exit()

print("\nDataset found successfully! ✅")


# ==========================================
# LOAD DATASET
# ==========================================

try:
    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully! ✅")

except Exception as error:

    print("\nERROR: Could not load dataset.")
    print(error)

    exit()


# ==========================================
# 1. DATASET SHAPE
# ==========================================

print("\n" + "=" * 60)
print("1. DATASET SHAPE")
print("=" * 60)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ==========================================
# 2. ALL COLUMN NAMES
# ==========================================

print("\n" + "=" * 60)
print("2. ALL COLUMNS")
print("=" * 60)

for index, column in enumerate(df.columns, start=1):
    print(f"{index}. {column}")


# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\n" + "=" * 60)
print("3. MISSING VALUES")
print("=" * 60)

missing_values = df.isnull().sum()
missing_values = missing_values[missing_values > 0]

if len(missing_values) == 0:
    print("No missing values found. ✅")
else:
    print(missing_values)


# ==========================================
# 4. DUPLICATE ROWS
# ==========================================

print("\n" + "=" * 60)
print("4. DUPLICATE ROWS")
print("=" * 60)

duplicate_count = df.duplicated().sum()

print(f"Duplicate rows: {duplicate_count}")


# ==========================================
# 5. DATE RANGE
# ==========================================

print("\n" + "=" * 60)
print("5. DATE RANGE")
print("=" * 60)


# Possible names for a date/time column
possible_date_columns = [
    "Data Acquisition Time",
    "Date_Acquisition_Time",
    "date",
    "Date",
    "datetime",
    "Datetime",
    "timestamp",
    "Timestamp"
]


date_column = None


# Find the first matching date column
for column in possible_date_columns:

    if column in df.columns:
        date_column = column
        break


# If a date column is found
if date_column is not None:

    print(f"Date column found: {date_column}")

    # Convert the column to datetime
    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    print(f"Earliest date: {df[date_column].min()}")
    print(f"Latest date  : {df[date_column].max()}")

    invalid_dates = df[date_column].isnull().sum()

    print(f"Invalid dates: {invalid_dates}")


# If no date column is found automatically
else:

    print("No date column was automatically identified.")

    print("\nColumns containing possible date/time information:")

    possible_columns = []

    for column in df.columns:

        if (
            "date" in column.lower()
            or "time" in column.lower()
        ):

            possible_columns.append(column)

            print(f"- {column}")

    if len(possible_columns) == 0:
        print("No possible date or time columns found.")


# ==========================================
# 6. DATA TYPES
# ==========================================

print("\n" + "=" * 60)
print("6. DATA TYPES")
print("=" * 60)

print(df.dtypes)


# ==========================================
# 7. NUMERICAL DATA SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("7. NUMERICAL DATA SUMMARY")
print("=" * 60)

numerical_columns = df.select_dtypes(
    include=["number"]
)

if numerical_columns.shape[1] > 0:
    print(numerical_columns.describe().T)
else:
    print("No numerical columns found.")


# ==========================================
# 8. FIRST 5 ROWS
# ==========================================

print("\n" + "=" * 60)
print("8. FIRST 5 ROWS")
print("=" * 60)

print(df.head())


# ==========================================
# 9. DATASET MEMORY USAGE
# ==========================================

print("\n" + "=" * 60)
print("9. DATASET MEMORY USAGE")
print("=" * 60)

memory_usage = (
    df.memory_usage(deep=True).sum()
    / (1024 * 1024)
)

print(
    f"Approximate memory usage: "
    f"{memory_usage:.2f} MB"
)


# ==========================================
# INSPECTION COMPLETE
# ==========================================

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60 + "\n")