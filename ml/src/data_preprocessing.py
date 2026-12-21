import json
from pathlib import Path

import pandas as pd

# Find main project folder
project_folder = Path(__file__).resolve().parents[2]
features_path = project_folder / "ml" / "features.json"

with features_path.open(encoding="utf-8") as features_file:
    feature_columns = [feature["name"] for feature in json.load(features_file)]

# Locate CSV file
file_path = (
    project_folder
    / "data"
    / "raw"
    / "data"
    / "raw"
    / "energydata_complete.csv"
)

# Load dataset
df = pd.read_csv(file_path)
# Remove unnecessary random columns
df = df.drop(columns=["rv1", "rv2"])

print("Columns after removing unnecessary columns:")
print(df.columns.tolist())

print("New dataset shape:", df.shape)
# Separate input features and target

X = df.drop(columns=["Appliances"])
y = df["Appliances"]

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nTarget Column:")
print(y.head())

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

# Separate input features and target

# Convert date into datetime format
df["date"] = pd.to_datetime(df["date"])

# Extract useful time information
df["hour"] = df["date"].dt.hour
df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.day_of_week

# Remove original date column
df = df.drop(columns=["date"])

# Separate input features and target
X = df.drop(columns=["Appliances"])
y = df["Appliances"]
X = X.loc[:, feature_columns]

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

from sklearn.model_selection import train_test_split

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Create processed data folder

processed_folder = project_folder / "data" / "processed"
processed_folder.mkdir(parents=True, exist_ok=True)

# Save training and testing data

X_train.to_csv(processed_folder / "X_train.csv", index=False)
X_test.to_csv(processed_folder / "X_test.csv", index=False)

y_train.to_csv(processed_folder / "y_train.csv", index=False)
y_test.to_csv(processed_folder / "y_test.csv", index=False)

print("\nProcessed datasets saved successfully!")