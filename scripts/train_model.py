import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("MACHINE LEARNING MODEL TRAINING")
print("=" * 75)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n[1/8] Loading final ML dataset...")

INPUT_FILE = "data/processed/polavaram_final_ml_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print(f"Records loaded: {len(df):,}")
print(f"Total columns: {len(df.columns)}")


# ============================================================
# 2. SORT DATA CHRONOLOGICALLY
# ============================================================

print("\n[2/8] Preparing chronological dataset...")

df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"]
)

df = df.sort_values(
    "Data Acquisition Time"
).reset_index(drop=True)

print("Dataset sorted chronologically.")


# ============================================================
# 3. DEFINE FEATURES AND TARGETS
# ============================================================

print("\n[3/8] Selecting ML features and prediction targets...")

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


X = df[feature_columns]

y_1h = df[target_1h]
y_3h = df[target_3h]

print(f"Input features: {len(feature_columns)}")
print(f"Target 1: {target_1h}")
print(f"Target 2: {target_3h}")


# ============================================================
# 4. TIME-BASED TRAIN / TEST SPLIT
# ============================================================

print("\n[4/8] Creating time-based train-test split...")

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_1h_train = y_1h.iloc[:split_index]
y_1h_test = y_1h.iloc[split_index:]

y_3h_train = y_3h.iloc[:split_index]
y_3h_test = y_3h.iloc[split_index:]


print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

print("\nTraining period:")
print(
    df["Data Acquisition Time"].iloc[0],
    "to",
    df["Data Acquisition Time"].iloc[split_index - 1]
)

print("\nTesting period:")
print(
    df["Data Acquisition Time"].iloc[split_index],
    "to",
    df["Data Acquisition Time"].iloc[-1]
)


# ============================================================
# 5. TRAIN 1-HOUR PREDICTION MODEL
# ============================================================

print("\n[5/8] Training 1-hour water-level prediction model...")

model_1h = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model_1h.fit(X_train, y_1h_train)

print("1-hour prediction model trained successfully.")


# ============================================================
# 6. TRAIN 3-HOUR PREDICTION MODEL
# ============================================================

print("\n[6/8] Training 3-hour water-level prediction model...")

model_3h = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model_3h.fit(X_train, y_3h_train)

print("3-hour prediction model trained successfully.")


# ============================================================
# 7. EVALUATE MODELS
# ============================================================

print("\n[7/8] Evaluating model performance...")


# ------------------------------
# 1-HOUR PREDICTION
# ------------------------------

predictions_1h = model_1h.predict(X_test)

mae_1h = mean_absolute_error(
    y_1h_test,
    predictions_1h
)

rmse_1h = np.sqrt(
    mean_squared_error(
        y_1h_test,
        predictions_1h
    )
)

r2_1h = r2_score(
    y_1h_test,
    predictions_1h
)


# ------------------------------
# 3-HOUR PREDICTION
# ------------------------------

predictions_3h = model_3h.predict(X_test)

mae_3h = mean_absolute_error(
    y_3h_test,
    predictions_3h
)

rmse_3h = np.sqrt(
    mean_squared_error(
        y_3h_test,
        predictions_3h
    )
)

r2_3h = r2_score(
    y_3h_test,
    predictions_3h
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("MODEL PERFORMANCE RESULTS")
print("=" * 75)


print("\n1-HOUR WATER LEVEL PREDICTION")
print("-" * 75)

print(f"MAE  : {mae_1h:.4f} meters")
print(f"RMSE : {rmse_1h:.4f} meters")
print(f"R² Score : {r2_1h:.4f}")


print("\n3-HOUR WATER LEVEL PREDICTION")
print("-" * 75)

print(f"MAE  : {mae_3h:.4f} meters")
print(f"RMSE : {rmse_3h:.4f} meters")
print(f"R² Score : {r2_3h:.4f}")


# ============================================================
# 8. SAVE MODELS AND RESULTS
# ============================================================

print("\n[8/8] Saving trained models...")

os.makedirs("models", exist_ok=True)

joblib.dump(
    model_1h,
    "models/polavaram_model_1h.pkl"
)

joblib.dump(
    model_3h,
    "models/polavaram_model_3h.pkl"
)


# Save predictions for later visualization

results_df = pd.DataFrame({
    "timestamp": df["Data Acquisition Time"].iloc[
        split_index:
    ].values,

    "actual_1h": y_1h_test.values,
    "predicted_1h": predictions_1h,

    "actual_3h": y_3h_test.values,
    "predicted_3h": predictions_3h
})

results_df.to_csv(
    "data/processed/model_predictions.csv",
    index=False
)


print("\nModels saved successfully!")

print("\n1-hour model:")
print("models/polavaram_model_1h.pkl")

print("\n3-hour model:")
print("models/polavaram_model_3h.pkl")

print("\nPrediction results:")
print("data/processed/model_predictions.csv")


print("\n" + "=" * 75)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 75)