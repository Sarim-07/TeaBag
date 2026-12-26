# TeaBag
Explainable Network Traffic Anomaly Detection Using Machine Learning

Random Forest classification of **Normal vs DoS** traffic from UNSW-NB15, with
three ways of handling class imbalance and SHAP explanations.

Results Explorer

The project includes an interactive Results Explorer dashboard for viewing the dataset, experimental results, confusion matrices, seed stability analysis and SHAP explanations.

Live Dashboard: https://sarim-07.github.io/TeaBag/dashboard/

The dashboard is hosted using GitHub Pages and can be accessed directly through the link above.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-tested.txt
```

`requirements-tested.txt` holds the exact versions behind the results below
(Python 3.14.7, Windows). `requirements.txt` is the unpinned list.

## Run

From the project root:

```bash
python Code/inspect_dataset.py      # optional
python Code/prepare_dataset.py
python Code/baseline_model.py
python Code/class_weight_model.py
python Code/smote_model.py
python Code/compare_models.py       # reads the three *_metrics.json files
python Code/shap_analysis.py
python Code/seed_stability.py       # optional, several minutes
python -m pytest tests
```

## Data

| Split | Rows | Normal | DoS |
|-------|-----:|-------:|----:|
| Train | 68,264 | 56,000 | 12,264 |
| Test  | 41,089 | 37,000 | 4,089 |

The official train/test split is kept. `id`, `attack_cat` and `label` are removed
from the 42 features. `proto`, `service` and `state` are categorical.

## Methods

All three use one-hot encoding (unknown categories ignored) and a 100-tree Random
Forest with seed 42.

- **Baseline:** original training data.
- **Class weighting:** `class_weight="balanced"`, which weights errors inversely
  to class frequency. No rows are added.
- **SMOTENC:** synthetic DoS rows until both classes have 56,000. It is applied
  to the training data only, before one-hot encoding. The test data is never
  resampled.

## Results (test set, seed 42)

| Model | Accuracy | DoS precision | DoS recall | DoS F1 | False alarms | Missed DoS |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 98.66 | 90.65 | 96.45 | 93.46 | 407 | 145 |
| Class weighting | 98.19 | 85.97 | 97.82 | 91.51 | 653 | 89 |
| SMOTENC | 98.26 | 86.62 | 97.65 | 91.80 | 617 | 96 |

Both balancing methods catch more DoS traffic than the baseline, at the cost of
more false alarms. The baseline has the best accuracy, precision and F1. Which
model is preferable depends on the relative cost of a missed attack and a false
alarm.

Confusion matrices are in `Results/*_confusion_matrix.png`. Full metrics, counts,
data hash and library versions are in `Results/*_metrics.json`.

### Variation across seeds (0, 1, 2, 3, 42)

Mean ± standard deviation, in percent:

| Model | DoS precision | DoS recall | DoS F1 |
|---|---:|---:|---:|
| Baseline | 90.58 ± 0.28 | 96.48 ± 0.15 | 93.44 ± 0.15 |
| Class weighting | 85.96 ± 0.22 | 96.99 ± 0.85 | 91.14 ± 0.46 |
| SMOTENC | 86.88 ± 0.21 | 97.62 ± 0.22 | 91.94 ± 0.15 |

Seed 42 is favourable for class weighting's recall (97.82 against a mean of
96.99). On average, recall is about 0.5 points above the baseline for class
weighting and 1.1 points for SMOTENC. Class weighting has the higher recall with
seed 42, but SMOTENC has the higher mean. Five seeds is not a significance test.

## Limitations

- **Overlap:** 1,395 test rows (3.4%) have the same feature values as a training
  row. On the other 39,694 rows, F1 is 93.13 (baseline), 91.10 (class weighting)
  and 91.40 (SMOTENC). The ranking is unchanged.
- **Duplicates:** there are repeated feature rows within the training set
  (12,568) and the test set (5,165). They have not been removed.
- **SMOTENC and integers:** integer columns keep their integer type, so
  interpolated values are converted back to integers. Binary-like columns such as
  `is_sm_ips_ports` are treated as numeric, not categorical.
- **No tuning:** default 0.5 threshold, no hyperparameter search, no separate
  validation set. Do not tune against the test set.
- **Scope:** results apply to Normal vs DoS in this dataset, not to other attack
  types or live traffic.
- **SHAP** explains the baseline model only.

## How results are reported

`compare_models.py` previously contained hand-typed values. It now reads the
saved metrics and stops if a file is missing, was made from different data, or
used different library versions. Re-run all three models after changing code, as
code changes are not detected.

The results above reproduce the earlier values for all three models.

SMOTENC results depend on the environment. With the same pinned packages, a
separate run on Python 3.12.3 gave accuracy 98.38, precision 87.36, recall 97.87
and F1 92.32. The cause of the difference has not been confirmed. Baseline and
class weighting matched in both environments.
