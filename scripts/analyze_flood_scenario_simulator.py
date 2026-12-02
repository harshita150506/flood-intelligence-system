import pandas as pd
import numpy as np
import os


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("HISTORICAL FLOOD SCENARIO ANALYSIS - POLAVARAM")
print("=" * 75)


# ============================================================
# FILE PATH
# ============================================================

DATA_FILE = "data/processed/polavaram_final_ml_dataset.csv"


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1/6] Loading historical Polavaram data...")

if not os.path.exists(DATA_FILE):
    print("\nERROR: Dataset not found!")
    print(f"Expected location: {DATA_FILE}")
    exit()

df = pd.read_csv(DATA_FILE)

print(f"Records loaded: {len(df):,}")


# ============================================================
# 2. PREPARE DATA
# ============================================================

print("\n[2/6] Preparing chronological water-level data...")

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"]
)

df = df.sort_values(
    "Data Acquisition Time"
).reset_index(drop=True)


WATER_LEVEL_COLUMN = (
    "River Water Level Telemetry Hourly (meter)"
)


# ============================================================
# 3. CALCULATE WATER-LEVEL CHANGES
# ============================================================

print("\n[3/6] Calculating water-level changes...")

# Change over approximately 1 hour
df["actual_change_1h"] = (
    df[WATER_LEVEL_COLUMN]
    - df[WATER_LEVEL_COLUMN].shift(1)
)

# Change over approximately 3 hours
df["actual_change_3h"] = (
    df[WATER_LEVEL_COLUMN]
    - df[WATER_LEVEL_COLUMN].shift(3)
)

# Change over approximately 6 hours
df["actual_change_6h"] = (
    df[WATER_LEVEL_COLUMN]
    - df[WATER_LEVEL_COLUMN].shift(6)
)


# ============================================================
# 4. FIND IMPORTANT WATER-LEVEL EVENTS
# ============================================================

print("\n[4/6] Identifying significant historical events...")

# Highest water-level records
highest_levels = df.nlargest(
    10,
    WATER_LEVEL_COLUMN
)

# Fastest rising periods
fastest_rises = df.nlargest(
    10,
    "actual_change_3h"
)

# Fastest falling periods
fastest_falls = df.nsmallest(
    10,
    "actual_change_3h"
)


# ============================================================
# 5. CREATE SCENARIO CANDIDATES
# ============================================================

print("\n[5/6] Selecting representative scenarios...")


# NORMAL SCENARIO
# Select a record close to the lower-middle range.

normal_level = df[WATER_LEVEL_COLUMN].quantile(0.25)

normal_candidate = df.iloc[
    (
        df[WATER_LEVEL_COLUMN]
        - normal_level
    ).abs().argsort().iloc[0]
]


# RISING SCENARIO
# Select a significant positive water-level rise.

rising_candidates = df[
    df["actual_change_3h"] > 0
]

if len(rising_candidates) > 0:

    rising_candidate = rising_candidates.loc[
        rising_candidates[
            "actual_change_3h"
        ].idxmax()
    ]

else:

    rising_candidate = normal_candidate


# HIGH WATER SCENARIO
# Select a record from the top 1% of levels.

high_level_threshold = df[
    WATER_LEVEL_COLUMN
].quantile(0.99)

high_candidates = df[
    df[WATER_LEVEL_COLUMN]
    >= high_level_threshold
]

if len(high_candidates) > 0:

    high_candidate = high_candidates.iloc[0]

else:

    high_candidate = df.iloc[-1]


# EXTREME SCENARIO
# Combine high water level and rapid increase.

df["scenario_score"] = (
    (
        df[WATER_LEVEL_COLUMN]
        / df[WATER_LEVEL_COLUMN].max()
    )
    * 0.7
    +
    (
        df["actual_change_3h"]
        .fillna(0)
        .clip(lower=0)
        /
        max(
            df["actual_change_3h"]
            .fillna(0)
            .clip(lower=0)
            .max(),
            0.0001
        )
    )
    * 0.3
)

extreme_candidate = df.loc[
    df["scenario_score"].idxmax()
]


# ============================================================
# FUNCTION TO PRINT A SCENARIO
# ============================================================

def print_scenario(name, record):

    print("\n" + "-" * 75)

    print(f"SCENARIO: {name}")

    print("-" * 75)

    print(
        f"Timestamp: "
        f"{record['Data Acquisition Time']}"
    )

    print(
        f"Water Level: "
        f"{record[WATER_LEVEL_COLUMN]:.3f} m"
    )

    print(
        f"1-Hour Change: "
        f"{record['actual_change_1h']:+.3f} m"
    )

    print(
        f"3-Hour Change: "
        f"{record['actual_change_3h']:+.3f} m"
    )

    print(
        f"6-Hour Change: "
        f"{record['actual_change_6h']:+.3f} m"
    )


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("\n[6/6] Generating flood scenario report...")


print("\n" + "=" * 75)
print("RECOMMENDED HISTORICAL SCENARIOS")
print("=" * 75)


print_scenario(
    "NORMAL CONDITIONS",
    normal_candidate
)

print_scenario(
    "RAPID WATER RISE",
    rising_candidate
)

print_scenario(
    "HIGH WATER LEVEL",
    high_candidate
)

print_scenario(
    "EXTREME FLOOD CONDITIONS",
    extreme_candidate
)


# ============================================================
# SAVE SCENARIOS
# ============================================================

scenario_data = pd.DataFrame([
    normal_candidate,
    rising_candidate,
    high_candidate,
    extreme_candidate
])

scenario_names = [
    "NORMAL",
    "RAPID_RISE",
    "HIGH_WATER",
    "EXTREME"
]

scenario_data.insert(
    0,
    "Scenario",
    scenario_names
)


OUTPUT_FILE = (
    "data/processed/flood_scenarios.csv"
)

scenario_data.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SCENARIO ANALYSIS SUMMARY")
print("=" * 75)

print(
    f"\nTotal historical records analyzed: "
    f"{len(df):,}"
)

print(
    f"Highest recorded water level: "
    f"{df[WATER_LEVEL_COLUMN].max():.3f} m"
)

print(
    f"Lowest recorded water level: "
    f"{df[WATER_LEVEL_COLUMN].min():.3f} m"
)

print(
    f"Maximum 3-hour rise: "
    f"{df['actual_change_3h'].max():+.3f} m"
)

print(
    f"Maximum 3-hour fall: "
    f"{df['actual_change_3h'].min():+.3f} m"
)

print(
    f"\nScenario data saved successfully:"
)

print(
    f"{OUTPUT_FILE}"
)


print("\n" + "=" * 75)
print("HISTORICAL FLOOD SCENARIO ANALYSIS COMPLETED")
print("=" * 75)