import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project folder
BASE_DIR = Path(__file__).resolve().parents[2]
with (BASE_DIR / "ml" / "features.json").open(encoding="utf-8") as features_file:
    feature_columns = [feature["name"] for feature in json.load(features_file)]

# Load training data
X_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_train.csv"
).loc[:, feature_columns]

y_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_train.csv"
)

# Load testing data
X_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_test.csv"
).loc[:, feature_columns]

y_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_test.csv"
)

# Create Decision Tree model
decision_tree = DecisionTreeRegressor(
    random_state=42
)

# Train model
decision_tree.fit(
    X_train,
    y_train.values.ravel()
)

# Make predictions
predictions = decision_tree.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

# Display results
print("DECISION TREE MODEL RESULTS")
print("---------------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Compare both models on the same reduced feature set
random_forest = joblib.load(BASE_DIR / "ml" / "models" / "random_forest.pkl")
random_forest_predictions = random_forest.predict(X_test)
rf_mae = mean_absolute_error(y_test, random_forest_predictions)
rf_mse = mean_squared_error(y_test, random_forest_predictions)
rf_rmse = rf_mse ** 0.5
rf_r2 = r2_score(y_test, random_forest_predictions)

comparison = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Random Forest": [rf_mae, rf_mse, rf_rmse, rf_r2],
    "Decision Tree": [
        mae,
        mse,
        rmse,
        r2
    ]
})

comparison.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

import matplotlib.pyplot as plt

# Compare model performance

metrics = ["MAE", "MSE", "RMSE", "R2 Score"]

random_forest_values = [rf_mae, rf_mse, rf_rmse, rf_r2]

decision_tree_values = [
    mae,
    mse,
    rmse,
    r2
]

x = range(len(metrics))

plt.figure(figsize=(10, 6))

plt.bar(
    [i - 0.2 for i in x],
    random_forest_values,
    width=0.4,
    label="Random Forest"
)

plt.bar(
    [i + 0.2 for i in x],
    decision_tree_values,
    width=0.4,
    label="Decision Tree"
)

plt.xticks(list(x), metrics)
plt.ylabel("Metric Values")
plt.title("Random Forest vs Decision Tree")
plt.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "model_comparison.png"
)

plt.show()