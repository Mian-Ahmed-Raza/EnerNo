import json
from pathlib import Path

import joblib
import pandas as pd

# Get the main project folder
BASE_DIR = Path(__file__).resolve().parents[2]
with (BASE_DIR / "ml" / "features.json").open(encoding="utf-8") as features_file:
    feature_columns = [feature["name"] for feature in json.load(features_file)]

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load test data
X_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_test.csv"
).loc[:, feature_columns]

y_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_test.csv"
)

# Load trained model
model = joblib.load(
    BASE_DIR / "ml" / "models" / "random_forest.pkl"
)

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# Display results
print("ENERNOVA AI - MODEL EVALUATION")
print("--------------------------------")

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# Save evaluation results

results = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Value": [mae, mse, rmse, r2]
})

results.to_csv(
    BASE_DIR / "model_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

# Compare actual and predicted values

comparison = pd.DataFrame({
    "Actual Energy": y_test.values.ravel(),
    "Predicted Energy": y_pred,
    "Absolute Error": abs(
        y_test.values.ravel() - y_pred
    )
})

# Save comparison
comparison.to_csv(
    BASE_DIR / "actual_vs_predicted.csv",
    index=False
)

print("\nActual vs Predicted Results:")
print(comparison.head(10))

print("\nComparison file saved successfully!")

import matplotlib.pyplot as plt

# Actual vs Predicted Graph

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test.values.ravel(),
    y_pred,
    alpha=0.5
)

plt.xlabel("Actual Energy (Wh)")
plt.ylabel("Predicted Energy (Wh)")

plt.title("Actual vs Predicted Energy Consumption")

# Perfect prediction reference line
minimum = min(y_test.values.min(), y_pred.min())
maximum = max(y_test.values.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "actual_vs_predicted.png"
)

plt.show()
# Model Performance Metrics Graph

metrics = {
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2 Score": r2
}

plt.figure(figsize=(8, 5))

plt.bar(
    metrics.keys(),
    metrics.values()
)

plt.title("EnerNova AI - Model Performance Metrics")
plt.ylabel("Metric Values")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "model_performance.png"
)

plt.show()