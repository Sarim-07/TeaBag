
import pandas as pd
from pathlib import Path

# Find project folder
project_path = Path(__file__).resolve().parent.parent

# Dataset paths
train_path = project_path / "Dataset" / "UNSW_NB15_training-set.csv"
test_path = project_path / "Dataset" / "UNSW_NB15_testing-set.csv"

# Load datasets
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("\n========== TRAINING DATASET ==========")
print("Shape:", train.shape)

print("\nColumns:")
print(train.columns.tolist())

print("\nAttack Categories:")
print(train["attack_cat"].value_counts(dropna=False))

print("\n========== TESTING DATASET ==========")
print("Shape:", test.shape)

print("\nAttack Categories:")
print(test["attack_cat"].value_counts(dropna=False))

print("\n========== DATA TYPES ==========")
print(train.dtypes)

print("\nDataset inspection completed!")
