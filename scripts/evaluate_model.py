import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("=" * 75)
print("GODAVARI FLOOD INTELLIGENCE SYSTEM")
print("MODEL PERFORMANCE EVALUATION")
print("=" * 75)


# ============================================================
# 1. LOAD PREDICTION RESULTS
# ============================================================

print("\n[1/5] Loading model predictions...")

predictions_file = "data/processed/model_predictions.csv"

df = pd.read_csv(predictions_file)

df["timestamp"] = pd.to_datetime(df["timestamp"])

print(f"Prediction records loaded: {len(df):,}")


# ============================================================
# 2. CALCULATE PERFORMANCE METRICS
# ============================================================

print("\n[2/5] Calculating performance metrics...")


# 1-hour prediction metrics

mae_1h = mean_absolute_error(
    df["actual_1h"],
    df["predicted_1h"]
)

rmse_1h = np.sqrt(
    mean_squared_error(
        df["actual_1h"],
        df["predicted_1h"]
    )
)

r2_1h = r2_score(
    df["actual_1h"],
    df["predicted_1h"]
)


# 3-hour prediction metrics

mae_3h = mean_absolute_error(
    df["actual_3h"],
    df["predicted_3h"]
)

rmse_3h = np.sqrt(
    mean_squared_error(
        df["actual_3h"],
        df["predicted_3h"]
    )
)

r2_3h = r2_score(
    df["actual_3h"],
    df["predicted_3h"]
)


print("\n1-HOUR MODEL")
print(f"MAE: {mae_1h:.4f} m")
print(f"RMSE: {rmse_1h:.4f} m")
print(f"R² Score: {r2_1h:.4f}")

print("\n3-HOUR MODEL")
print(f"MAE: {mae_3h:.4f} m")
print(f"RMSE: {rmse_3h:.4f} m")
print(f"R² Score: {r2_3h:.4f}")


# ============================================================
# 3. CREATE OUTPUT DIRECTORY
# ============================================================

print("\n[3/5] Creating evaluation visualizations...")

output_dir = "data/visualizations/model_evaluation"

os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 4. ACTUAL VS PREDICTED GRAPHS
# ============================================================

print("\n[4/5] Creating actual vs predicted graphs...")


# Plot only the first 300 records for readability

plot_df = df.head(300)


# ------------------------------------------------------------
# 1-HOUR PREDICTION GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    plot_df["timestamp"],
    plot_df["actual_1h"],
    label="Actual Water Level"
)

plt.plot(
    plot_df["timestamp"],
    plot_df["predicted_1h"],
    label="Predicted Water Level",
    linestyle="--"
)

plt.title(
    "1-Hour Ahead Water Level Prediction - Actual vs Predicted"
)

plt.xlabel("Time")
plt.ylabel("Water Level (meters)")

plt.legend()
plt.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    f"{output_dir}/actual_vs_predicted_1h.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 3-HOUR PREDICTION GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    plot_df["timestamp"],
    plot_df["actual_3h"],
    label="Actual Water Level"
)

plt.plot(
    plot_df["timestamp"],
    plot_df["predicted_3h"],
    label="Predicted Water Level",
    linestyle="--"
)

plt.title(
    "3-Hour Ahead Water Level Prediction - Actual vs Predicted"
)

plt.xlabel("Time")
plt.ylabel("Water Level (meters)")

plt.legend()
plt.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    f"{output_dir}/actual_vs_predicted_3h.png",
    dpi=300
)

plt.close()


# ============================================================
# 5. PREDICTION ERROR DISTRIBUTION
# ============================================================

print("\n[5/5] Creating prediction error analysis...")


df["error_1h"] = (
    df["actual_1h"] -
    df["predicted_1h"]
)

df["error_3h"] = (
    df["actual_3h"] -
    df["predicted_3h"]
)


plt.figure(figsize=(12, 6))

plt.hist(
    df["error_1h"],
    bins=50,
    alpha=0.7,
    label="1-Hour Prediction Error"
)

plt.hist(
    df["error_3h"],
    bins=50,
    alpha=0.7,
    label="3-Hour Prediction Error"
)

plt.title("Distribution of Water Level Prediction Errors")

plt.xlabel("Prediction Error (meters)")
plt.ylabel("Frequency")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    f"{output_dir}/prediction_error_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MODEL EVALUATION SUMMARY")
print("=" * 75)

print("\nVisualizations created successfully!")

print("\nFiles saved:")

print(
    f"- {output_dir}/actual_vs_predicted_1h.png"
)

print(
    f"- {output_dir}/actual_vs_predicted_3h.png"
)

print(
    f"- {output_dir}/prediction_error_distribution.png"
)


print("\n" + "=" * 75)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 75)