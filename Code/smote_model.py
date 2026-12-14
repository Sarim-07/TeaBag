"""Random Forest trained on SMOTENC-balanced training data."""
import pandas as pd
from imblearn.over_sampling import SMOTENC

from experiment_utils import (build_model, categorical_columns, load_data,
                              save_confusion_matrix, save_metrics)


def balance_with_smotenc(X_train, y_train, categorical, seed=42):
    """Oversample the training data only, and check the result."""
    if not categorical:
        raise ValueError("SMOTENC needs at least one categorical column.")
    # Column names are valid for DataFrame input in imbalanced-learn.
    sampler = SMOTENC(categorical_features=categorical, random_state=seed)
    X_res, y_res = sampler.fit_resample(X_train, y_train)

    counts = pd.Series(y_res).value_counts()
    if counts.nunique() != 1:
        raise RuntimeError(f"Classes not balanced: {counts.to_dict()}")
    if list(X_res.columns) != list(X_train.columns):
        raise RuntimeError("SMOTENC changed the columns.")
    for column in categorical:
        new = set(X_res[column]) - set(X_train[column])
        if new:
            raise RuntimeError(f"Invented categories in {column}: {new}")
    return X_res, y_res


def class_counts(y):
    counts = pd.Series(y).value_counts()
    return {"Normal": int(counts[0]), "DoS": int(counts[1])}


def main():
    X_train, y_train, X_test, y_test = load_data()
    categorical = categorical_columns(X_train)
    X_res, y_res = balance_with_smotenc(X_train, y_train, categorical)

    before, after = class_counts(y_train), class_counts(y_res)
    print("Categorical features:", categorical)
    print("Training distribution before SMOTENC:", before)
    print("Training distribution after SMOTENC: ", after)

    model = build_model(categorical)
    model.fit(X_res, y_res)
    y_pred = model.predict(X_test)

    save_metrics("smotenc", "SMOTENC", X_train, X_test, y_test, y_pred,
                 extra={"train_before": before, "train_after": after})
    save_confusion_matrix(y_test, y_pred, "Random Forest - SMOTENC",
                          "smote_confusion_matrix.png")


if __name__ == "__main__":
    main()
