import pandas as pd
import joblib
import os


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("INTERACTIVE FLOOD SCENARIO SIMULATOR")
print("=" * 75)


# ============================================================
# FILE PATHS
# ============================================================

SCENARIO_FILE = "data/processed/flood_scenarios.csv"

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
# RISK THRESHOLDS
# ============================================================

NORMAL_LEVEL = 18.0
ALERT_LEVEL = 20.0
WARNING_LEVEL = 22.0
CRITICAL_LEVEL = 25.0


# ============================================================
# CHECK FILES
# ============================================================

print("\n[1/6] Checking required files...")

required_files = [
    SCENARIO_FILE,
    MODEL_1H_PATH,
    MODEL_3H_PATH
]

for file in required_files:

    if not os.path.exists(file):

        print(f"\nERROR: Required file not found: {file}")
        exit()

print("All required files found successfully.")


# ============================================================
# LOAD SCENARIOS
# ============================================================

print("\n[2/6] Loading historical flood scenarios...")

df = pd.read_csv(SCENARIO_FILE)

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"]
)

print(f"Scenarios available: {len(df)}")


# ============================================================
# DISPLAY AVAILABLE SCENARIOS
# ============================================================

print("\n" + "=" * 75)
print("AVAILABLE FLOOD SCENARIOS")
print("=" * 75)

for index, row in df.iterrows():

    print(
        f"{index + 1}. "
        f"{row['Scenario']}"
    )

    print(
        f"   Timestamp: "
        f"{row['Data Acquisition Time']}"
    )

    print(
        f"   Water Level: "
        f"{row['River Water Level Telemetry Hourly (meter)']:.3f} m"
    )

    print()


# ============================================================
# USER SELECTION
# ============================================================

print("=" * 75)

while True:

    try:

        choice = int(
            input(
                f"Select a scenario (1-{len(df)}): "
            )
        )

        if 1 <= choice <= len(df):

            break

        else:

            print(
                "Please enter a valid scenario number."
            )

    except ValueError:

        print(
            "Invalid input. Please enter a number."
        )


selected = df.iloc[choice - 1]

print("\nSelected Scenario:")

print(
    selected["Scenario"]
)


# ============================================================
# LOAD ML MODELS
# ============================================================

print("\n[3/6] Loading trained AI models...")

model_1h = joblib.load(
    MODEL_1H_PATH
)

model_3h = joblib.load(
    MODEL_3H_PATH
)

print("AI models loaded successfully.")


# ============================================================
# PREPARE ML FEATURES
# ============================================================

print("\n[4/6] Preparing scenario data for AI analysis...")

X_scenario = pd.DataFrame(
    [selected[FEATURE_COLUMNS]]
)

print(
    f"ML features prepared: {len(FEATURE_COLUMNS)}"
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n[5/6] Generating AI water-level predictions...")

prediction_1h = model_1h.predict(
    X_scenario
)[0]

prediction_3h = model_3h.predict(
    X_scenario
)[0]

current_level = selected[
    "River Water Level Telemetry Hourly (meter)"
]

print(
    f"Current Water Level: "
    f"{current_level:.3f} m"
)

print(
    f"Predicted Level After 1 Hour: "
    f"{prediction_1h:.3f} m"
)

print(
    f"Predicted Level After 3 Hours: "
    f"{prediction_3h:.3f} m"
)


# ============================================================
# TREND ANALYSIS
# ============================================================

print("\n[6/6] Performing intelligent risk analysis...")

change_3h = prediction_3h - current_level


def calculate_trend(change):

    if change >= 1.0:
        return "RAPIDLY RISING"

    elif change >= 0.2:
        return "RISING"

    elif change <= -1.0:
        return "RAPIDLY FALLING"

    elif change <= -0.2:
        return "FALLING"

    return "STABLE"


trend = calculate_trend(change_3h)


def calculate_risk(level, trend):

    if level >= CRITICAL_LEVEL:

        return (
            "CRITICAL",
            "FLOOD EMERGENCY",
            "IMMEDIATE ACTION REQUIRED"
        )

    elif level >= WARNING_LEVEL:

        return (
            "HIGH",
            "FLOOD WARNING",
            "HIGH PRIORITY"
        )

    elif level >= ALERT_LEVEL:

        return (
            "MODERATE",
            "FLOOD ALERT",
            "INCREASED MONITORING"
        )

    elif level >= NORMAL_LEVEL:

        return (
            "LOW",
            "CAUTION",
            "CONTINUOUS MONITORING"
        )

    elif trend == "RAPIDLY RISING":

        return (
            "MODERATE",
            "RAPID WATER RISE ALERT",
            "INCREASE MONITORING"
        )

    else:

        return (
            "NORMAL",
            "NO IMMEDIATE FLOOD THREAT",
            "ROUTINE MONITORING"
        )


maximum_level = max(
    current_level,
    prediction_1h,
    prediction_3h
)

risk, alert, priority = calculate_risk(
    maximum_level,
    trend
)


# ============================================================
# PREVENTIVE ACTION ENGINE
# ============================================================

def get_actions(risk):

    actions = {

        "CRITICAL": [
            "Activate emergency flood response protocol",
            "Issue immediate evacuation warnings",
            "Deploy emergency response teams",
            "Prepare emergency shelters",
            "Coordinate with disaster management authorities",
            "Close high-risk roads and bridges"
        ],

        "HIGH": [
            "Issue flood warning to vulnerable communities",
            "Prepare evacuation teams",
            "Increase monitoring frequency",
            "Deploy emergency response personnel",
            "Identify vulnerable infrastructure"
        ],

        "MODERATE": [
            "Increase water-level monitoring",
            "Notify relevant authorities",
            "Prepare emergency response resources",
            "Monitor downstream areas"
        ],

        "LOW": [
            "Maintain continuous monitoring",
            "Monitor rainfall and upstream conditions",
            "Keep emergency resources on standby"
        ],

        "NORMAL": [
            "Continue routine monitoring",
            "Maintain regular sensor data collection",
            "Update predictions when new data arrives"
        ]
    }

    return actions[risk]


recommended_actions = get_actions(risk)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FLOOD INTELLIGENCE SCENARIO REPORT")
print("=" * 75)

print(
    f"\nSCENARIO: {selected['Scenario']}"
)

print(
    f"TIMESTAMP: "
    f"{selected['Data Acquisition Time']}"
)

print("\nCURRENT CONDITIONS")
print("-" * 75)

print(
    f"Current Water Level: "
    f"{current_level:.3f} m"
)

print(
    f"Actual Historical 3-Hour Change: "
    f"{selected['actual_change_3h']:+.3f} m"
)

print(
    f"AI Predicted 3-Hour Change: "
    f"{change_3h:+.3f} m"
)

print(
    f"Water-Level Trend: "
    f"{trend}"
)


print("\nAI FORECAST")
print("-" * 75)

print(
    f"1-Hour Prediction: "
    f"{prediction_1h:.3f} m"
)

print(
    f"3-Hour Prediction: "
    f"{prediction_3h:.3f} m"
)


print("\nFLOOD RISK ASSESSMENT")
print("-" * 75)

print(f"RISK LEVEL: {risk}")

print(f"ALERT STATUS: {alert}")

print(f"RESPONSE PRIORITY: {priority}")


print("\nRECOMMENDED PREVENTIVE ACTIONS")
print("-" * 75)

for index, action in enumerate(
    recommended_actions,
    start=1
):

    print(
        f"{index}. {action}"
    )


print("\n" + "=" * 75)
print("SCENARIO SIMULATION COMPLETED SUCCESSFULLY")
print("=" * 75)