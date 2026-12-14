"""Shared loading, validation, evaluation and reporting for the experiments."""
import hashlib
import json
import platform
from pathlib import Path

import imblearn
import matplotlib
import pandas as pd
import sklearn

matplotlib.use("Agg")  # save figures without opening blocking windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_PATH / "Dataset" / "Prepared"
RESULTS_PATH = PROJECT_PATH / "Results"
DATA_FILES = ["X_train.csv", "y_train.csv", "X_test.csv", "y_test.csv"]
CLASS_NAMES = ["Normal", "DoS"]


def categorical_columns(X):
    """Non-numeric columns (works with both pandas 2 and pandas 3)."""
    return X.select_dtypes(exclude="number").columns.tolist()


def validate_data(X_train, y_train, X_test, y_test):
    """Fail early, with a clear message, if the prepared data is unusable."""
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test columns (or their order) differ.")
    leaked = {"id", "attack_cat", "label", "target"} & set(X_train.columns)
    if leaked:
        raise ValueError(f"Target or ID columns among the features: {leaked}")
    for name, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
        if len(X) != len(y):
            raise ValueError(f"{name}: {len(X)} feature rows, {len(y)} labels.")
        if X.isna().any().any():
            raise ValueError(f"{name}: features contain missing values.")
        if set(pd.unique(y)) != {0, 1}:
            raise ValueError(f"{name}: labels must be 0 and 1, both present.")


def load_data():
    X_train = pd.read_csv(DATA_PATH / "X_train.csv")
    y_train = pd.read_csv(DATA_PATH / "y_train.csv").values.ravel()
    X_test = pd.read_csv(DATA_PATH / "X_test.csv")
    y_test = pd.read_csv(DATA_PATH / "y_test.csv").values.ravel()
    validate_data(X_train, y_train, X_test, y_test)
    return X_train, y_train, X_test, y_test


def data_fingerprint():
    """Hash of the prepared files, so results from different data never mix."""
    digest = hashlib.sha256()
    for name in DATA_FILES:
        digest.update((DATA_PATH / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def build_model(categorical, class_weight=None, seed=42):
    """One-hot encoding + Random Forest, matching the baseline settings."""
    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough")
    forest = RandomForestClassifier(
        n_estimators=100, class_weight=class_weight,
        random_state=seed, n_jobs=-1)
    return Pipeline([("preprocessor", preprocessor), ("classifier", forest)])


def unseen_mask(X_train, X_test):
    """True for test rows whose features never occur in the training data."""
    train_rows = set(X_train.itertuples(index=False, name=None))
    return [row not in train_rows
            for row in X_test.itertuples(index=False, name=None)]


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "dos_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "dos_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "dos_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                             "fn": int(fn), "tp": int(tp)},
    }


def save_metrics(key, model_name, X_train, X_test, y_test, y_pred, extra=None):
    """Print the evaluation and write Results/<key>_metrics.json."""
    unseen = unseen_mask(X_train, X_test)
    report = {
        "model": model_name,
        **compute_metrics(y_test, y_pred),
        "unseen_test_rows_only": compute_metrics(y_test[unseen], y_pred[unseen]),
        "data_sha256": data_fingerprint(),
        "versions": {"python": platform.python_version(),
                     "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__,
                     "imbalanced-learn": imblearn.__version__},
        **(extra or {}),
    }
    RESULTS_PATH.mkdir(exist_ok=True)
    path = RESULTS_PATH / f"{key}_metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n{model_name} RESULTS")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                digits=4))
    print("Confusion matrix:", report["confusion_matrix"])
    print(f"Metrics saved to {path}")
    return report


def save_confusion_matrix(y_true, y_pred, title, filename):
    RESULTS_PATH.mkdir(exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=[0, 1]), annot=True,
                fmt="d", cmap="Blues", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / filename)
    plt.close()
