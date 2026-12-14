
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from experiment_utils import save_metrics

# Find project folder
project_path = Path(__file__).resolve().parent.parent
data_path = project_path / "Dataset" / "Prepared"
results_path = project_path / "Results"

results_path.mkdir(parents=True, exist_ok=True)

# Load prepared data
X_train = pd.read_csv(data_path / "X_train.csv")
X_test = pd.read_csv(data_path / "X_test.csv")
y_train = pd.read_csv(data_path / "y_train.csv").values.ravel()
y_test = pd.read_csv(data_path / "y_test.csv").values.ravel()

# Identify categorical and numerical columns
categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()
numerical_columns = X_train.select_dtypes(include="number").columns.tolist()

print("Categorical features:", categorical_columns)
print("Numerical features:", len(numerical_columns))

# Convert categorical features into numerical form
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numerical", "passthrough", numerical_columns)
    ]
)

# Create Random Forest pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("\n========== BASELINE RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "DoS"]
))

# Save structured metrics for compare_models.py
save_metrics("baseline", "Baseline", X_train, X_test, y_test, y_pred)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "DoS"]
)

display.plot()
plt.title("Random Forest Baseline - Normal vs DoS")
plt.savefig(results_path / "baseline_confusion_matrix.png")
plt.close()

print("\nConfusion matrix saved in Results/")
print("Baseline training and evaluation completed!")
