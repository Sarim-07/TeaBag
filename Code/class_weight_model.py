"""Random Forest with class_weight="balanced" (no resampling)."""
from experiment_utils import (build_model, categorical_columns, load_data,
                              save_confusion_matrix, save_metrics)


def main():
    X_train, y_train, X_test, y_test = load_data()
    model = build_model(categorical_columns(X_train), class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    save_metrics("class_weight", "Class Weighting", X_train, X_test, y_test,
                 y_pred)
    save_confusion_matrix(y_test, y_pred, "Random Forest - Class Weighting",
                          "class_weight_confusion_matrix.png")


if __name__ == "__main__":
    main()
