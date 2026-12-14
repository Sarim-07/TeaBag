"""Build the comparison table and graph from the saved metrics files."""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_utils import RESULTS_PATH, data_fingerprint

KEYS = ["baseline", "class_weight", "smotenc"]
COLUMNS = {"accuracy": "Accuracy", "dos_precision": "DoS Precision",
           "dos_recall": "DoS Recall", "dos_f1": "DoS F1-score"}


def load_reports(results_path, fingerprint):
    """Read all metrics files; refuse missing, stale or mismatched ones."""
    reports = []
    for key in KEYS:
        path = results_path / f"{key}_metrics.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run the {key} experiment first.")
        report = json.loads(path.read_text())
        if report["data_sha256"] != fingerprint:
            raise SystemExit(f"{path.name} is stale: the data has changed.")
        reports.append(report)
    if any(r["versions"] != reports[0]["versions"] for r in reports):
        raise SystemExit("Library versions differ. Re-run all experiments.")
    return reports


def main():
    reports = load_reports(RESULTS_PATH, data_fingerprint())
    table = pd.DataFrame(
        [[r["model"]] + [round(100 * r[k], 4) for k in COLUMNS]
         for r in reports],
        columns=["Model", *COLUMNS.values()])
    table.to_csv(RESULTS_PATH / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

    print("\nHighest score per metric:")
    for metric in COLUMNS.values():
        best = table.loc[table[metric].idxmax()]
        print(f"{metric}: {best['Model']} ({best[metric]:.4f}%)")

    x, width = np.arange(len(table)), 0.19
    fig, ax = plt.subplots(figsize=(12, 7))
    for i, metric in enumerate(COLUMNS.values()):
        bars = ax.bar(x + (i - 1.5) * width, table[metric], width,
                      label=metric)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylabel("Percentage (%), axis starts at 80")
    ax.set_xlabel("Machine Learning Models")
    ax.set_title("Comparison of Random Forest Models")
    ax.set_xticks(x, table["Model"])
    ax.set_ylim(80, 101)
    ax.legend(ncols=4, loc="upper center")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "model_comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
