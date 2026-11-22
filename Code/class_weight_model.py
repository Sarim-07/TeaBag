
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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

# PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# RANDOM FOREST WITH CLASS WEIGHTING
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# TRAIN MODEL
model.fit(X_train, y_train)

# PREDICTIONS
y_pred = model.predict(X_test)

# EVALUATION
print("\nCLASS WEIGHTING RESULTS")
print("-----------------------")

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
plt.title("Random Forest - Class Weighting")
plt.tight_layout()

plt.savefig(results_path / "class_weight_confusion_matrix.png")
plt.show()

print("\nClass weighting experiment completed!")
