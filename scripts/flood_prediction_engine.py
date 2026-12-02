import pandas as pd
import joblib
import os


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("REAL-TIME FLOOD PREDICTION ENGINE")
print("=" * 75)


# ============================================================
# FILE PATHS
# ============================================================

DATA_FILE = "data/processed/polavaram_final_ml_dataset.csv"

MODEL_1H_PATH = "models/polavaram_model_1h.pkl"
MODEL_3H_PATH = "models/polavaram_model_3h.pkl"


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1/6] Loading latest station data...")

if not os.path.exists(DATA_FILE):
    print("ERROR: ML dataset not found!")
    exit()

df = pd.read_csv(DATA_FILE)

print(f"Total records loaded: {len(df):,}")


# ============================================================
# 2. PREPARE CHRONOLOGICAL DATA
# ============================================================

print("\n[2/6] Preparing latest water-level information...")

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"]
)

df = df.sort_values(
    "Data Acquisition Time"
).reset_index(drop=True)

latest_record = df.iloc[-1]

print("\nLatest available reading:")

print(
    "Timestamp:",
    latest_record["Data Acquisition Time"]
)

print(
    "Current Water Level:",
    round(
        latest_record[
            "River Water Level Telemetry Hourly (meter)"
        ],
        3
    ),
    "meters"
)


# ============================================================
# 3. DEFINE ML FEATURES
# ============================================================

print("\n[3/6] Preparing ML features...")

FEATURE_COLUMNS = [
    "River Water Level Telemetry Hourly (meter)",

    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "Is_Monsoon",

    "water_level_lag_1h",
    "water_level_lag_3h",
    "water_level_lag_6h",
    "water_level_lag_12h",
    "water_level_lag_24h",

    "water_level_change_1h",
    "water_level_change_3h",
    "water_level_change_6h",
    "water_level_change_12h",
    "water_level_change_24h",

    "rolling_mean_3h",
    "rolling_mean_6h",
    "rolling_mean_12h",
    "rolling_mean_24h",

    "rolling_std_3h",
    "rolling_std_6h",
    "rolling_std_12h",
    "rolling_std_24h",

    "rolling_max_3h",
    "rolling_max_6h",
    "rolling_max_12h",
    "rolling_max_24h"
]

X_latest = pd.DataFrame(
    [latest_record[FEATURE_COLUMNS]]
)

print(
    f"Features prepared: {len(FEATURE_COLUMNS)}"
)


# ============================================================
# 4. LOAD TRAINED MODELS
# ============================================================

print("\n[4/6] Loading trained ML models...")

if not os.path.exists(MODEL_1H_PATH):
    print("ERROR: 1-hour model not found!")
    exit()

if not os.path.exists(MODEL_3H_PATH):
    print("ERROR: 3-hour model not found!")
    exit()


model_1h = joblib.load(
    MODEL_1H_PATH
)

model_3h = joblib.load(
    MODEL_3H_PATH
)

print("Models loaded successfully.")


# ============================================================
# 5. MAKE PREDICTIONS
# ============================================================

print("\n[5/6] Predicting future water levels...")

prediction_1h = model_1h.predict(
    X_latest
)[0]

prediction_3h = model_3h.predict(
    X_latest
)[0]


print("\nPredicted Water Levels:")

print(
    f"1 Hour Ahead: {prediction_1h:.3f} meters"
)

print(
    f"3 Hours Ahead: {prediction_3h:.3f} meters"
)


# ============================================================
# 6. FLOOD RISK ANALYSIS
# ============================================================

print("\n[6/6] Performing flood risk analysis...")


def calculate_risk(current_level, predicted_level):

    increase = predicted_level - current_level

    # Risk classification based on water level
    if predicted_level >= 25:
        risk = "HIGH RISK"

    elif predicted_level >= 22:
        risk = "MODERATE RISK"

    elif predicted_level >= 18:
        risk = "LOW RISK"

    else:
        risk = "NORMAL"

    return risk, increase


risk_1h, increase_1h = calculate_risk(
    latest_record[
        "River Water Level Telemetry Hourly (meter)"
    ],
    prediction_1h
)

risk_3h, increase_3h = calculate_risk(
    latest_record[
        "River Water Level Telemetry Hourly (meter)"
    ],
    prediction_3h
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FLOOD PREDICTION REPORT")
print("=" * 75)

current_level = latest_record[
    "River Water Level Telemetry Hourly (meter)"
]

print(
    f"\nCurrent Water Level: {current_level:.3f} meters"
)

print(
    f"\n1-HOUR FORECAST"
)

print(
    f"Predicted Level: {prediction_1h:.3f} meters"
)

print(
    f"Expected Change: {increase_1h:+.3f} meters"
)

print(
    f"Risk Level: {risk_1h}"
)


print(
    f"\n3-HOUR FORECAST"
)

print(
    f"Predicted Level: {prediction_3h:.3f} meters"
)

print(
    f"Expected Change: {increase_3h:+.3f} meters"
)

print(
    f"Risk Level: {risk_3h}"
)


print("\n" + "=" * 75)
print("PREDICTION ENGINE COMPLETED SUCCESSFULLY")
print("=" * 75)