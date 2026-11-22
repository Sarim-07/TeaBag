
import pandas as pd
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

# LOAD DATA
X_train = pd.read_csv(X_train_path)
y_train = pd.read_csv(y_train_path).values.ravel()

# IDENTIFY CATEGORICAL FEATURES
categorical_features = X_train.select_dtypes(
    include=["object", "str"]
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

# CONVERT TO DENSE NUMERICAL ARRAY
X_train_processed = X_train_processed.toarray()
X_train_processed = X_train_processed.astype(float)

# RANDOM FOREST MODEL
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# TRAIN MODEL
model.fit(X_train_processed, y_train)

print("Random Forest model trained successfully!")

# SELECT SAMPLE FOR SHAP
X_sample = X_train_processed[:500]

# FEATURE NAMES
feature_names = preprocessor.get_feature_names_out()

# SHAP EXPLAINER
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

# SHAP SUMMARY PLOT
plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values[:, :, 1],
    X_sample,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Feature Importance - Random Forest")
plt.tight_layout()

# SAVE RESULTS
results_path = project_path / "Results"
results_path.mkdir(exist_ok=True)

plt.savefig(
    results_path / "shap_summary.png",
    bbox_inches="tight"
)

plt.show()

print("SHAP analysis completed!")
print("SHAP graph saved in Results folder.")
