import pandas as pd
import joblib
import os


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("INTELLIGENT FLOOD ALERT AND PREVENTIVE RESPONSE SYSTEM")
print("=" * 75)


# ============================================================
# FILE PATHS
# ============================================================

DATA_FILE = "data/processed/polavaram_final_ml_dataset.csv"

MODEL_1H_PATH = "models/polavaram_model_1h.pkl"
MODEL_3H_PATH = "models/polavaram_model_3h.pkl"


# ============================================================
# ML FEATURES
# ============================================================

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


# ============================================================
# FLOOD RISK THRESHOLDS
# NOTE:
# These are prototype thresholds for demonstration.
# They can later be replaced with official station-specific
# warning and danger levels.
# ============================================================

NORMAL_LEVEL = 18.0
ALERT_LEVEL = 20.0
WARNING_LEVEL = 22.0
CRITICAL_LEVEL = 25.0


# ============================================================
# LOAD DATA
# ============================================================

print("\n[1/7] Loading station data...")

if not os.path.exists(DATA_FILE):
    print("ERROR: Dataset not found!")
    exit()

df = pd.read_csv(DATA_FILE)

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"]
)

df = df.sort_values(
    "Data Acquisition Time"
).reset_index(drop=True)

print(f"Records loaded: {len(df):,}")


# ============================================================
# GET LATEST WATER LEVEL
# ============================================================

print("\n[2/7] Reading latest water-level information...")

latest_record = df.iloc[-1]

current_level = latest_record[
    "River Water Level Telemetry Hourly (meter)"
]

timestamp = latest_record[
    "Data Acquisition Time"
]

station = latest_record.get(
    "Station",
    "Polavaram"
)

print(f"Station: {station}")
print(f"Timestamp: {timestamp}")
print(f"Current Water Level: {current_level:.3f} m")


# ============================================================
# PREPARE ML FEATURES
# ============================================================

print("\n[3/7] Preparing AI prediction features...")

X_latest = pd.DataFrame(
    [latest_record[FEATURE_COLUMNS]]
)

print(
    f"Features prepared: {len(FEATURE_COLUMNS)}"
)


# ============================================================
# LOAD AI MODELS
# ============================================================

print("\n[4/7] Loading trained prediction models...")

model_1h = joblib.load(
    MODEL_1H_PATH
)

model_3h = joblib.load(
    MODEL_3H_PATH
)

print("AI models loaded successfully.")


# ============================================================
# GENERATE WATER LEVEL PREDICTIONS
# ============================================================

print("\n[5/7] Generating future water-level predictions...")

prediction_1h = model_1h.predict(
    X_latest
)[0]

prediction_3h = model_3h.predict(
    X_latest
)[0]

print(
    f"1-Hour Prediction: {prediction_1h:.3f} m"
)

print(
    f"3-Hour Prediction: {prediction_3h:.3f} m"
)


# ============================================================
# WATER LEVEL TREND ANALYSIS
# ============================================================

print("\n[6/7] Analyzing water-level trend...")


def calculate_trend(current, future):

    change = future - current

    if change >= 1.0:
        return "RAPIDLY RISING", change

    elif change >= 0.2:
        return "RISING", change

    elif change <= -1.0:
        return "RAPIDLY FALLING", change

    elif change <= -0.2:
        return "FALLING", change

    else:
        return "STABLE", change


trend, expected_change = calculate_trend(
    current_level,
    prediction_3h
)

print(f"Trend: {trend}")
print(
    f"Expected Change in 3 Hours: "
    f"{expected_change:+.3f} m"
)


# ============================================================
# RISK CLASSIFICATION
# ============================================================

print("\n[7/7] Determining flood risk and preventive response...")


def calculate_risk(current, predicted, trend):

    # Use the maximum predicted level
    risk_level = max(current, predicted)

    if risk_level >= CRITICAL_LEVEL:

        return {
            "risk": "CRITICAL",
            "alert": "FLOOD EMERGENCY",
            "priority": "IMMEDIATE ACTION REQUIRED"
        }

    elif risk_level >= WARNING_LEVEL:

        return {
            "risk": "HIGH",
            "alert": "FLOOD WARNING",
            "priority": "HIGH PRIORITY"
        }

    elif risk_level >= ALERT_LEVEL:

        return {
            "risk": "MODERATE",
            "alert": "FLOOD ALERT",
            "priority": "INCREASED MONITORING"
        }

    elif risk_level >= NORMAL_LEVEL:

        return {
            "risk": "LOW",
            "alert": "CAUTION",
            "priority": "CONTINUOUS MONITORING"
        }

    else:

        # A rapidly rising river can increase risk even when
        # the current water level is relatively low.
        if trend == "RAPIDLY RISING":

            return {
                "risk": "MODERATE",
                "alert": "RAPID WATER RISE ALERT",
                "priority": "INCREASE MONITORING"
            }

        return {
            "risk": "NORMAL",
            "alert": "NO IMMEDIATE FLOOD THREAT",
            "priority": "ROUTINE MONITORING"
        }


risk_result = calculate_risk(
    current_level,
    prediction_3h,
    trend
)


# ============================================================
# PREVENTIVE ACTION ENGINE
# ============================================================

def get_recommended_actions(risk):

    if risk == "CRITICAL":

        return [

            "Activate emergency flood response protocol",

            "Issue immediate evacuation warnings for vulnerable areas",

            "Deploy emergency response teams",

            "Coordinate with district disaster management authorities",

            "Prepare emergency shelters and medical support",

            "Consider closure of high-risk roads and bridges"
        ]

    elif risk == "HIGH":

        return [

            "Issue flood warning to potentially affected communities",

            "Prepare evacuation teams and emergency shelters",

            "Increase water-level monitoring frequency",

            "Deploy disaster response personnel to high-risk areas",

            "Identify roads and infrastructure vulnerable to flooding"
        ]

    elif risk == "MODERATE":

        return [

            "Increase monitoring frequency",

            "Notify relevant disaster management authorities",

            "Prepare emergency response resources",

            "Monitor vulnerable downstream areas",

            "Issue precautionary alerts if water levels continue rising"
        ]

    elif risk == "LOW":

        return [

            "Maintain continuous water-level monitoring",

            "Monitor rainfall and upstream water conditions",

            "Keep emergency resources on standby"
        ]

    else:

        return [

            "Continue routine monitoring",

            "Maintain regular data collection",

            "Update predictions when new sensor readings arrive"
        ]


recommended_actions = get_recommended_actions(
    risk_result["risk"]
)


# ============================================================
# FINAL FLOOD INTELLIGENCE REPORT
# ============================================================

print("\n")
print("=" * 75)
print("FLOOD INTELLIGENCE REPORT")
print("=" * 75)

print(f"\nStation: {station}")
print(f"Analysis Time: {timestamp}")

print("\nCURRENT CONDITIONS")
print("-" * 75)

print(
    f"Current Water Level: {current_level:.3f} m"
)

print(
    f"Water Level Trend: {trend}"
)

print(
    f"Expected 3-Hour Change: "
    f"{expected_change:+.3f} m"
)


print("\nAI WATER LEVEL FORECAST")
print("-" * 75)

print(
    f"Predicted Level After 1 Hour: "
    f"{prediction_1h:.3f} m"
)

print(
    f"Predicted Level After 3 Hours: "
    f"{prediction_3h:.3f} m"
)


print("\nFLOOD RISK ASSESSMENT")
print("-" * 75)

print(
    f"RISK LEVEL: {risk_result['risk']}"
)

print(
    f"ALERT STATUS: {risk_result['alert']}"
)

print(
    f"PRIORITY: {risk_result['priority']}"
)


print("\nRECOMMENDED PREVENTIVE ACTIONS")
print("-" * 75)

for index, action in enumerate(
    recommended_actions,
    start=1
):

    print(f"{index}. {action}")


print("\n" + "=" * 75)
print("FLOOD ALERT ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 75)