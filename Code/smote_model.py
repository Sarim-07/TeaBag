
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from imblearn.over_sampling import SMOTENC

# PROJECT PATHS
project_path = Path(__file__).resolve().parent.parent

X_train_path = project_path / "Dataset" / "Prepared" / "X_train.csv"
X_test_path = project_path / "Dataset" / "Prepared" / "X_test.csv"
y_train_path = project_path / "Dataset" / "Prepared" / "y_train.csv"
y_test_path = project_path / "Dataset" / "Prepared" / "y_test.csv"

# LOAD DATA
X_train = pd.read_csv(X_train_path)
X_test = pd.read_csv(X_test_path)
y_train = pd.read_csv(y_train_path).values.ravel()
y_test = pd.read_csv(y_test_path).values.ravel()

# IDENTIFY CATEGORICAL FEATURES
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

# APPLY SMOTENC TO TRAINING DATA ONLY
smote = SMOTENC(
    categorical_features=categorical_features,
    random_state=42
)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train, y_train
)

print("Original training distribution:")
print(pd.Series(y_train).value_counts())

print("\nTraining distribution after SMOTE:")
print(pd.Series(y_train_balanced).value_counts())

# PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# TRANSFORM DATA
X_train_processed = preprocessor.fit_transform(X_train_balanced)
X_test_processed = preprocessor.transform(X_test)

# RANDOM FOREST MODEL
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# TRAIN MODEL
model.fit(X_train_processed, y_train_balanced)

# PREDICTIONS
y_pred = model.predict(X_test_processed)

# EVALUATION
print("\nSMOTE RESULTS")
print("-------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("DoS Precision:", precision_score(y_test, y_pred, pos_label=1))
print("DoS Recall:", recall_score(y_test, y_pred, pos_label=1))
print("DoS F1 Score:", f1_score(y_test, y_pred, pos_label=1))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "DoS"]))

# CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)

results_path = project_path / "Results"
results_path.mkdir(exist_ok=True)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "DoS"],
    yticklabels=["Normal", "DoS"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest - SMOTE")
plt.tight_layout()

plt.savefig(results_path / "smote_confusion_matrix.png")
plt.show()

print("\nSMOTE experiment completed!")
