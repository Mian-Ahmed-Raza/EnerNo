import json
from pathlib import Path

import joblib

# Find project folder
project_folder = Path(__file__).resolve().parents[2]
with (project_folder / "ml" / "features.json").open(encoding="utf-8") as features_file:
    feature_columns = [feature["name"] for feature in json.load(features_file)]

# Load saved Random Forest model
model_path = project_folder / "ml" / "models" / "random_forest.pkl"

model = joblib.load(model_path)

print("Random Forest model loaded successfully!")

import pandas as pd

# Load testing data
processed_folder = project_folder / "data" / "processed"
X_test = pd.read_csv(processed_folder / "X_test.csv").loc[:, feature_columns]

# Select one sample
sample = X_test.iloc[[0]]

# Predict energy consumption
prediction = model.predict(sample)

print("\nPredicted Energy Consumption:", prediction[0], "Wh")

# Get actual energy consumption
actual = pd.read_csv(processed_folder / "y_test.csv")

print("Predicted Value:", prediction[0], "Wh")
print("Actual Value:", actual.iloc[0, 0], "Wh")

# Calculate prediction error
error = abs(actual.iloc[0, 0] - prediction[0])

print("Prediction Error:", error, "Wh")

# Predict first 10 testing samples
samples = X_test.head(10)

predictions = model.predict(samples)

results = pd.DataFrame({
    "Actual": actual.iloc[:10, 0].values,
    "Predicted": predictions
})

results["Error"] = abs(
    results["Actual"] - results["Predicted"]
)

print("\nMultiple Predictions:")
print(results)

average_error = results["Error"].mean()

print("\nAverage Prediction Error:", average_error, "Wh")