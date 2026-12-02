import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# GODAVARI FLOOD INTELLIGENCE SYSTEM
# ADVANCED MODEL VALIDATION
# ============================================================


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("ADVANCED MODEL VALIDATION AND BASELINE COMPARISON")
print("=" * 75)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "polavaram_final_ml_dataset.csv"
)

MODEL_1H_FILE = (
    PROJECT_DIR
    / "models"
    / "polavaram_model_1h.pkl"
)

MODEL_3H_FILE = (
    PROJECT_DIR
    / "models"
    / "polavaram_model_3h.pkl"
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n[1/8] Loading final ML dataset...")

print(f"Dataset path:\n{DATA_FILE}")

if not DATA_FILE.exists():
    print("\nERROR: Dataset file not found!")
    raise SystemExit(1)

df = pd.read_csv(DATA_FILE)

print(f"\nDataset loaded successfully! ✅")
print(f"Records loaded: {len(df):,}")
print(f"Total columns: {len(df.columns)}")


# ============================================================
# 3. PREPARE CHRONOLOGICAL DATA
# ============================================================

print("\n[2/8] Preparing chronological dataset...")

DATE_COLUMN = "Data Acquisition Time"

df[DATE_COLUMN] = pd.to_datetime(
    df[DATE_COLUMN],
    errors="coerce"
)

invalid_dates = df[DATE_COLUMN].isna().sum()

if invalid_dates > 0:
    print(
        f"WARNING: {invalid_dates} invalid date values found."
    )

    df = df.dropna(
        subset=[DATE_COLUMN]
    ).reset_index(drop=True)


df = df.sort_values(
    DATE_COLUMN
).reset_index(drop=True)

print("Dataset sorted chronologically. ✅")

print(
    f"Date range: "
    f"{df[DATE_COLUMN].min()} "
    f"to "
    f"{df[DATE_COLUMN].max()}"
)


# ============================================================
# 4. DEFINE FEATURES AND TARGETS
# ============================================================

print("\n[3/8] Preparing ML features and targets...")


feature_columns = [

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


target_1h = "target_water_level_1h"
target_3h = "target_water_level_3h"


# Check required columns

required_columns = (
    feature_columns
    + [
        target_1h,
        target_3h
    ]
)

missing_columns = [

    column

    for column in required_columns

    if column not in df.columns
]


if missing_columns:

    print("\nERROR: Required columns missing!")

    for column in missing_columns:
        print(f"- {column}")

    raise SystemExit(1)


print(f"Input features: {len(feature_columns)}")
print(f"1-hour target: {target_1h}")
print(f"3-hour target: {target_3h}")


# ============================================================
# 5. DATA LEAKAGE CHECK
# ============================================================

print("\n[4/8] Checking for potential data leakage...")


print("\nChecking whether target columns appear as features...")

target_leakage = [

    feature

    for feature in feature_columns

    if feature in [
        target_1h,
        target_3h
    ]
]


if target_leakage:

    print("\nWARNING: TARGET LEAKAGE DETECTED! ❌")

    for feature in target_leakage:
        print(f"- {feature}")

    raise SystemExit(1)

else:

    print(
        "Target columns are not used as input features. ✅"
    )


# ------------------------------------------------------------
# Check correlations
# ------------------------------------------------------------

print("\nChecking feature correlations with targets...")


suspicious_features = []


for feature in feature_columns:

    corr_1h = df[feature].corr(
        df[target_1h]
    )

    corr_3h = df[feature].corr(
        df[target_3h]
    )


    if (
        abs(corr_1h) > 0.9999
        or
        abs(corr_3h) > 0.9999
    ):

        suspicious_features.append(
            (
                feature,
                corr_1h,
                corr_3h
            )
        )


if suspicious_features:

    print(
        "\nVery high correlations detected "
        "(review recommended):"
    )

    for feature, corr_1h, corr_3h in suspicious_features:

        print(f"\nFeature: {feature}")

        print(
            f"Correlation with 1h target: "
            f"{corr_1h:.6f}"
        )

        print(
            f"Correlation with 3h target: "
            f"{corr_3h:.6f}"
        )

else:

    print(
        "No near-perfect feature correlations detected. ✅"
    )


# ============================================================
# 6. CREATE CHRONOLOGICAL TEST SET
# ============================================================

print("\n[5/8] Creating chronological test dataset...")


split_index = int(
    len(df) * 0.80
)


train_df = df.iloc[
    :split_index
].copy()


test_df = df.iloc[
    split_index:
].copy()


X_test = test_df[
    feature_columns
]


y_test_1h = test_df[
    target_1h
]


y_test_3h = test_df[
    target_3h
]


print(f"\nTraining records: {len(train_df):,}")
print(f"Testing records : {len(test_df):,}")


print(
    f"\nTraining period:\n"
    f"{train_df[DATE_COLUMN].min()} "
    f"to "
    f"{train_df[DATE_COLUMN].max()}"
)


print(
    f"\nTesting period:\n"
    f"{test_df[DATE_COLUMN].min()} "
    f"to "
    f"{test_df[DATE_COLUMN].max()}"
)


# ============================================================
# 7. LOAD TRAINED MODELS
# ============================================================

print("\n[6/8] Loading trained models...")


if not MODEL_1H_FILE.exists():

    print(
        f"\nERROR: 1-hour model not found:\n"
        f"{MODEL_1H_FILE}"
    )

    raise SystemExit(1)


if not MODEL_3H_FILE.exists():

    print(
        f"\nERROR: 3-hour model not found:\n"
        f"{MODEL_3H_FILE}"
    )

    raise SystemExit(1)


model_1h = joblib.load(
    MODEL_1H_FILE
)


model_3h = joblib.load(
    MODEL_3H_FILE
)


print("1-hour model loaded successfully. ✅")
print("3-hour model loaded successfully. ✅")


# ============================================================
# 8. MODEL VS BASELINE COMPARISON
# ============================================================

print(
    "\n[7/8] Comparing AI models with "
    "persistence baseline..."
)


current_level = test_df[
    "River Water Level Telemetry Hourly (meter)"
]


# ------------------------------------------------------------
# PERSISTENCE BASELINE
#
# Assumption:
# Future water level = Current water level
# ------------------------------------------------------------


baseline_pred_1h = current_level.copy()

baseline_pred_3h = current_level.copy()


# ------------------------------------------------------------
# AI MODEL PREDICTIONS
# ------------------------------------------------------------


model_pred_1h = model_1h.predict(
    X_test
)


model_pred_3h = model_3h.predict(
    X_test
)


# ============================================================
# METRIC FUNCTION
# ============================================================


def calculate_metrics(
    actual,
    predicted
):

    mae = mean_absolute_error(
        actual,
        predicted
    )


    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


    r2 = r2_score(
        actual,
        predicted
    )


    return {

        "mae": mae,

        "rmse": rmse,

        "r2": r2

    }


# ============================================================
# CALCULATE RESULTS
# ============================================================


baseline_1h_metrics = calculate_metrics(
    y_test_1h,
    baseline_pred_1h
)


model_1h_metrics = calculate_metrics(
    y_test_1h,
    model_pred_1h
)


baseline_3h_metrics = calculate_metrics(
    y_test_3h,
    baseline_pred_3h
)


model_3h_metrics = calculate_metrics(
    y_test_3h,
    model_pred_3h
)


# ============================================================
# IMPROVEMENT FUNCTION
# ============================================================


def calculate_improvement(
    baseline_error,
    model_error
):

    if baseline_error == 0:

        return 0.0


    improvement = (
        (
            baseline_error
            -
            model_error
        )
        /
        baseline_error
    ) * 100


    return improvement


improvement_1h = calculate_improvement(
    baseline_1h_metrics["mae"],
    model_1h_metrics["mae"]
)


improvement_3h = calculate_improvement(
    baseline_3h_metrics["mae"],
    model_3h_metrics["mae"]
)


# ============================================================
# FINAL REPORT
# ============================================================


print("\n")
print("=" * 75)
print("MODEL VALIDATION RESULTS")
print("=" * 75)


# ------------------------------------------------------------
# 1-HOUR RESULTS
# ------------------------------------------------------------


print("\n1-HOUR WATER LEVEL PREDICTION")

print("-" * 75)


print("\nPersistence Baseline:")

print(
    f"MAE  : "
    f"{baseline_1h_metrics['mae']:.4f} m"
)

print(
    f"RMSE : "
    f"{baseline_1h_metrics['rmse']:.4f} m"
)

print(
    f"R²   : "
    f"{baseline_1h_metrics['r2']:.4f}"
)


print("\nAI Random Forest Model:")

print(
    f"MAE  : "
    f"{model_1h_metrics['mae']:.4f} m"
)

print(
    f"RMSE : "
    f"{model_1h_metrics['rmse']:.4f} m"
)

print(
    f"R²   : "
    f"{model_1h_metrics['r2']:.4f}"
)


print(
    f"\nMAE Improvement over baseline: "
    f"{improvement_1h:.2f}%"
)


# ------------------------------------------------------------
# 3-HOUR RESULTS
# ------------------------------------------------------------


print("\n")
print("3-HOUR WATER LEVEL PREDICTION")

print("-" * 75)


print("\nPersistence Baseline:")

print(
    f"MAE  : "
    f"{baseline_3h_metrics['mae']:.4f} m"
)

print(
    f"RMSE : "
    f"{baseline_3h_metrics['rmse']:.4f} m"
)

print(
    f"R²   : "
    f"{baseline_3h_metrics['r2']:.4f}"
)


print("\nAI Random Forest Model:")

print(
    f"MAE  : "
    f"{model_3h_metrics['mae']:.4f} m"
)

print(
    f"RMSE : "
    f"{model_3h_metrics['rmse']:.4f} m"
)

print(
    f"R²   : "
    f"{model_3h_metrics['r2']:.4f}"
)


print(
    f"\nMAE Improvement over baseline: "
    f"{improvement_3h:.2f}%"
)


# ============================================================
# FINAL CONCLUSION
# ============================================================


print("\n")
print("=" * 75)
print("VALIDATION CONCLUSION")
print("=" * 75)


if improvement_1h > 0:

    print(
        "\n1-hour AI model performs better "
        "than the persistence baseline. ✅"
    )

else:

    print(
        "\n1-hour AI model does not outperform "
        "the persistence baseline."
    )


if improvement_3h > 0:

    print(
        "3-hour AI model performs better "
        "than the persistence baseline. ✅"
    )

else:

    print(
        "3-hour AI model does not outperform "
        "the persistence baseline."
    )


print("\n")
print("=" * 75)
print("VALIDATION COMPLETED SUCCESSFULLY")
print("=" * 75)