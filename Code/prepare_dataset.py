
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

# Keep only Normal and DoS traffic
train = train[train["attack_cat"].isin(["Normal", "DoS"])].copy()
test = test[test["attack_cat"].isin(["Normal", "DoS"])].copy()

# Create binary target
train["target"] = train["attack_cat"].map({"Normal": 0, "DoS": 1})
test["target"] = test["attack_cat"].map({"Normal": 0, "DoS": 1})

# Remove columns that should not be model features
drop_columns = ["id", "attack_cat", "label", "target"]

X_train = train.drop(columns=drop_columns)
y_train = train["target"]

X_test = test.drop(columns=drop_columns)
y_test = test["target"]

# Save prepared datasets
output_path = project_path / "Dataset" / "Prepared"
output_path.mkdir(parents=True, exist_ok=True)

X_train.to_csv(output_path / "X_train.csv", index=False)
X_test.to_csv(output_path / "X_test.csv", index=False)
y_train.to_csv(output_path / "y_train.csv", index=False)
y_test.to_csv(output_path / "y_test.csv", index=False)

print("========== PREPARATION COMPLETE ==========")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nPrepared files saved in Dataset/Prepared")
