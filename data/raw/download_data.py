
from pathlib import Path
import requests

# Dataset download link
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"

# Find the project's data/raw folder
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data" / "raw"

# Create the folder if it does not exist
data_folder.mkdir(parents=True, exist_ok=True)

# Dataset file location
file_path = data_folder / "energydata_complete.csv"

print("Downloading EnergyWise AI dataset...")

# Download dataset
response = requests.get(DATA_URL, timeout=90)
response.raise_for_status()

# Save dataset
file_path.write_bytes(response.content)

print("Dataset downloaded successfully!")
print("Saved at:", file_path)
