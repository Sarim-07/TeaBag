

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# PROJECT PATHS
project_path = Path(__file__).resolve().parent.parent

X_train_path = project_path / "Dataset" / "Prepared" / "X_train.csv"
y_train_path = project_path / "Dataset" / "Prepared" / "y_train.csv"

results_path = project_path / "Results"
results_path.mkdir(exist_ok=True)

# LOAD DATA
X_train = pd.read_csv(X_train_path)
y_train = pd.read_csv(y_train_path).values.ravel()

# IDENTIFY CATEGORICAL FEATURES
categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

# PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# TRANSFORM DATA
X_train_processed = preprocessor.fit_transform(X_train)

# CONVERT TO DENSE ARRAY IF NECESSARY
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

X_train_processed = np.asarray(X_train_processed, dtype=float)

# RANDOM FOREST MODEL
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# TRAIN MODEL
print("Training Random Forest model...")
model.fit(X_train_processed, y_train)

print("Random Forest model trained successfully!")

# SELECT A REPRODUCIBLE RANDOM SAMPLE
rng = np.random.default_rng(42)

sample_size = min(500, len(X_train_processed))

sample_indices = rng.choice(
    len(X_train_processed),
    size=sample_size,
    replace=False
)

X_sample = X_train_processed[sample_indices]

# FEATURE NAMES
feature_names = preprocessor.get_feature_names_out()

# SHAP EXPLAINER
print("Calculating SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# GET SHAP VALUES FOR DOS CLASS (CLASS 1)
values = shap_values.values

if values.ndim == 3:
    dos_shap_values = values[:, :, 1]
else:
    dos_shap_values = values

# SHAP SUMMARY PLOT
plt.figure(figsize=(10, 7))

shap.summary_plot(
    dos_shap_values,
    X_sample,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Summary - DoS Detection")
plt.tight_layout()

plt.savefig(
    results_path / "shap_summary.png",
    bbox_inches="tight"
)

plt.close()

# SHAP FEATURE IMPORTANCE
importance_values = np.abs(dos_shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP Value": importance_values
})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP Value",
    ascending=False
)

# SAVE FEATURE IMPORTANCE CSV
importance_df.to_csv(
    results_path / "shap_feature_importance.csv",
    index=False
)

# SHAP BAR PLOT
plt.figure(figsize=(10, 7))

top_features = importance_df.head(15).sort_values(
    by="Mean Absolute SHAP Value"
)

plt.barh(
    top_features["Feature"],
    top_features["Mean Absolute SHAP Value"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.title("Top 15 Important Features - DoS Detection")
plt.tight_layout()

plt.savefig(
    results_path / "shap_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

# DISPLAY RESULTS
print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

print("\nSHAP analysis completed!")
print("Generated files:")
print("- shap_summary.png")
print("- shap_feature_importance.png")
print("- shap_feature_importance.csv")
