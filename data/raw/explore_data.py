import pandas as pd
from pathlib import Path

# Find the dataset
project_folder = Path(__file__).resolve().parent
file_path = project_folder / "data" / "raw" / "energydata_complete.csv"

# Load the CSV file
df = pd.read_csv(file_path)

# Display first 5 rows
print("\nFIRST 5 ROWS")
print(df.head())

# Display dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Display all column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Display statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())


print("\nEnergy Consumption Statistics:")
print(df["Appliances"].describe())

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.hist(df["Appliances"], bins=30)

plt.title("Household Energy Consumption")
plt.xlabel("Energy Consumption (Wh)")
plt.ylabel("Number of Readings")

plt.show()

plt.figure(figsize=(8, 5))

plt.scatter(df["T_out"], df["Appliances"], alpha=0.3)

plt.title("Outdoor Temperature vs Energy Consumption")
plt.xlabel("Outdoor Temperature")
plt.ylabel("Energy Consumption (Wh)")

plt.show()

correlation = df["T_out"].corr(df["Appliances"])

print("Temperature and Energy Correlation:", correlation)


# Find correlation of all numeric columns with Appliances
correlations = df.corr(numeric_only=True)["Appliances"]

# Sort correlations from highest to lowest
correlations = correlations.sort_values(ascending=False)

print("\nCorrelation with Energy Consumption:")
print(correlations)

import seaborn as sns

plt.figure(figsize=(16, 12))

correlation_matrix = df.corr(numeric_only=True)

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    annot=False
)

plt.title("EnergyWise AI - Correlation Heatmap")
plt.show()