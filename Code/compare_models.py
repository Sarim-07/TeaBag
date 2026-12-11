
import matplotlib.pyplot as plt
import numpy as np
import csv
from pathlib import Path

# PROJECT PATHS
project_path = Path(__file__).resolve().parent.parent
results_path = project_path / "Results"
results_path.mkdir(exist_ok=True)

# MODEL RESULTS (percentages)
models = ["Baseline", "Class Weighting", "SMOTENC"]

model_results = {
    "Baseline": {
        "Accuracy": 98.66,
        "DoS Precision": 90.65,
        "DoS Recall": 96.45,
        "DoS F1-score": 93.46
    },
    "Class Weighting": {
        "Accuracy": 98.1942,
        "DoS Precision": 85.9660,
        "DoS Recall": 97.8234,
        "DoS F1-score": 91.5122
    },
    "SMOTENC": {
        "Accuracy": 98.2647,
        "DoS Precision": 86.6161,
        "DoS Recall": 97.6522,
        "DoS F1-score": 91.8037
    }
}

metrics = [
    "Accuracy",
    "DoS Precision",
    "DoS Recall",
    "DoS F1-score"
]

# EXPORT RESULTS TO CSV
csv_path = results_path / "model_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(["Model"] + metrics)

    for model in models:
        writer.writerow(
            [model] + [model_results[model][metric] for metric in metrics]
        )

print("MODEL COMPARISON RESULTS")
print("------------------------")

for model in models:
    print(f"\n{model}")
    for metric in metrics:
        print(f"{metric}: {model_results[model][metric]:.4f}%")

# IDENTIFY BEST MODEL FOR EACH METRIC
print("\nBEST MODEL FOR EACH METRIC")
print("--------------------------")

for metric in metrics:
    best_model = max(
        models,
        key=lambda model: model_results[model][metric]
    )

    best_score = model_results[best_model][metric]

    print(f"{metric}: {best_model} ({best_score:.4f}%)")

# PREPARE DATA FOR GRAPH
x = np.arange(len(models))
width = 0.19

fig, ax = plt.subplots(figsize=(12, 7))

for i, metric in enumerate(metrics):
    values = [model_results[model][metric] for model in models]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=metric
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        fontsize=8,
        padding=2
    )

# GRAPH FORMATTING
ax.set_ylabel("Percentage (%)")
ax.set_xlabel("Machine Learning Models")
ax.set_title("Comparison of Random Forest Models")

ax.set_xticks(x)
ax.set_xticklabels(models)

ax.set_ylim(80, 101)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# SAVE GRAPH
graph_path = results_path / "model_comparison.png"

plt.savefig(graph_path, dpi=300, bbox_inches="tight")

print("\nFILES GENERATED SUCCESSFULLY")
print("-----------------------------")
print(f"Comparison graph: {graph_path}")
print(f"Comparison CSV: {csv_path}")

plt.show()
