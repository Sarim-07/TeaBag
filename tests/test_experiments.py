import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Code"))

from compare_models import KEYS, load_reports
from experiment_utils import (categorical_columns, compute_metrics,
                              unseen_mask, validate_data)
from smote_model import balance_with_smotenc


def toy_data():
    X = pd.DataFrame({"proto": ["tcp", "udp"] * 20, "bytes": range(40)})
    y = np.array([0] * 30 + [1] * 10)
    return X, y


def test_compute_metrics():
    m = compute_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert m["dos_precision"] == pytest.approx(2 / 3)
    assert m["dos_recall"] == pytest.approx(2 / 3)


def test_smotenc_balances_without_touching_input():
    X, y = toy_data()
    original = X.copy()
    X_res, y_res = balance_with_smotenc(X, y, categorical_columns(X))
    assert (y_res == 0).sum() == (y_res == 1).sum() == 30
    assert set(X_res["proto"]) <= {"tcp", "udp"}
    pd.testing.assert_frame_equal(X, original)


def test_validation_rejects_reordered_columns():
    X, y = toy_data()
    with pytest.raises(ValueError, match="columns"):
        validate_data(X, y, X[["bytes", "proto"]], y)


def test_unseen_mask():
    X, _ = toy_data()
    test = pd.DataFrame({"proto": ["tcp", "tcp"], "bytes": [0, 999]})
    assert unseen_mask(X, test) == [False, True]


def test_comparison_refuses_missing_and_stale_results(tmp_path):
    with pytest.raises(SystemExit, match="Missing"):
        load_reports(tmp_path, "abc")
    for key in KEYS:
        (tmp_path / f"{key}_metrics.json").write_text(
            json.dumps({"data_sha256": "old", "versions": {}}))
    with pytest.raises(SystemExit, match="stale"):
        load_reports(tmp_path, "abc")
