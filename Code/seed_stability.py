"""Repeat all three experiments over several seeds to see how much they vary.

Progress is saved after each seed. Delete Results/seed_stability.csv to force a
fresh run (for example after changing code or library versions).
"""
import pandas as pd

from experiment_utils import (RESULTS_PATH, build_model, categorical_columns,
                              compute_metrics, data_fingerprint, load_data)
from smote_model import balance_with_smotenc

SEEDS = [0, 1, 2, 3, 42]
METRICS = ["accuracy", "dos_precision", "dos_recall", "dos_f1"]


def main():
    X_train, y_train, X_test, y_test = load_data()
    categorical = categorical_columns(X_train)
    path = RESULTS_PATH / "seed_stability.csv"
    fingerprint = data_fingerprint()[:12]
    rows = []
    if path.exists():  # resume an interrupted run on the same data
        saved = pd.read_csv(path, dtype={"data": str})
        rows = saved[saved["data"] == fingerprint].to_dict("records")
    done = {row["seed"] for row in rows}
    for seed in SEEDS:
        if seed in done:
            continue
        resampled = balance_with_smotenc(X_train, y_train, categorical, seed)
        runs = {"Baseline": (None, X_train, y_train),
                "Class Weighting": ("balanced", X_train, y_train),
                "SMOTENC": (None, *resampled)}
        for name, (weight, X, y) in runs.items():
            model = build_model(categorical, weight, seed).fit(X, y)
            scores = compute_metrics(y_test, model.predict(X_test))
            rows.append({"model": name, "seed": seed, "data": fingerprint,
                         **{m: 100 * scores[m] for m in METRICS}})
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"seed {seed} done", flush=True)

    results = pd.DataFrame(rows)
    print(results.groupby("model")[METRICS].agg(["mean", "std"]).T.round(3))


if __name__ == "__main__":
    main()
