import json
from pathlib import Path

import pandas as pd

# Find main project folder
project_folder = Path(__file__).resolve().parents[2]

# Find processed data folder
processed_folder = project_folder / "data" / "processed"
features_path = project_folder / "ml" / "features.json"

with features_path.open(encoding="utf-8") as features_file:
    feature_columns = [feature["name"] for feature in json.load(features_file)]

# Load training data
X_train = pd.read_csv(processed_folder / "X_train.csv").loc[:, feature_columns]
y_train = pd.read_csv(processed_folder / "y_train.csv")

# Load testing data
X_test = pd.read_csv(processed_folder / "X_test.csv").loc[:, feature_columns]
y_test = pd.read_csv(processed_folder / "y_test.csv")

print("Training and testing data loaded!")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

from sklearn.linear_model import LinearRegression

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train.values.ravel())

print("\nLinear Regression model trained successfully!")

import joblib

# Create models folder
models_folder = project_folder / "ml" / "models"
models_folder.mkdir(parents=True, exist_ok=True)

# Save trained model
joblib.dump(model, models_folder / "linear_regression.pkl")

print("Model saved successfully!")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train.values.ravel())

print("\nRandom Forest model trained successfully!")

# Make Random Forest predictions
rf_pred = rf_model.predict(X_test)

# Calculate evaluation metrics
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Evaluation Results:")
print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("R2 Score:", rf_r2)
# Save Random Forest model
joblib.dump(rf_model, models_folder / "random_forest.pkl")

print("\nRandom Forest model saved successfully!")

from sklearn.ensemble import GradientBoostingRegressor

# Create Gradient Boosting model
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

# Train the model
gb_model.fit(X_train, y_train.values.ravel())

print("\nGradient Boosting model trained successfully!")

# Make predictions
gb_pred = gb_model.predict(X_test)

# Calculate evaluation metrics
gb_mae = mean_absolute_error(y_test, gb_pred)
gb_mse = mean_squared_error(y_test, gb_pred)
gb_r2 = r2_score(y_test, gb_pred)

print("\nGradient Boosting Evaluation Results:")
print("MAE:", gb_mae)
print("MSE:", gb_mse)
print("R2 Score:", gb_r2)

# Save Gradient Boosting model
joblib.dump(gb_model, models_folder / "gradient_boosting.pkl")

print("\nGradient Boosting model saved successfully!")

import pandas as pd

comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [mae, rf_mae, gb_mae],
    "MSE": [mse, rf_mse, gb_mse],
    "R2 Score": [r2, rf_r2, gb_r2]
})

print("\nMODEL COMPARISON")
print(comparison)

best_model = comparison.loc[comparison["R2 Score"].idxmax()]

print("\nBest Model:", best_model["Model"])