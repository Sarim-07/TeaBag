
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# PROJECT PATH
project_path = Path(__file__).resolve().parent.parent
results_path = project_path / "Results"
results_path.mkdir(exist_ok=True)

# MODEL RESULTS
models = ["Baseline", "Class Weighting", "SMOTE"]

accuracy = [98.66, 98.19, 98.26]
precision = [90.65, 85.97, 86.62]
recall = [96.45, 97.82, 97.65]
f1 = [93.46, 91.51, 91.80]

# PLOT COMPARISON
x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(10, 6))

plt.bar(x - 1.5 * width, accuracy, width, label="Accuracy")
plt.bar(x - 0.5 * width, precision, width, label="DoS Precision")
plt.bar(x + 0.5 * width, recall, width, label="DoS Recall")
plt.bar(x + 1.5 * width, f1, width, label="DoS F1-score")

plt.ylabel("Percentage (%)")
plt.title("Random Forest Model Comparison")
plt.xticks(x, models)
plt.ylim(80, 100)
plt.legend()
plt.tight_layout()

plt.savefig(results_path / "model_comparison.png")
plt.show()

print("Model comparison graph saved successfully!")
