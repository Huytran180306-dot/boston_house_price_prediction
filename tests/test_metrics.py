"""Kiểm thử các độ đo hồi quy và tiện ích tạo bảng."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import markdown_table, regression_metrics


def test_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    m = regression_metrics(y, y)
    assert m["MSE"] == 0 and m["RMSE"] == 0 and m["MAE"] == 0 and m["MAPE"] == 0
    assert m["R2"] == 1


def test_metrics_match_hand_calculation():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert m["MSE"] == pytest.approx(1 / 3)
    assert m["RMSE"] == pytest.approx(math.sqrt(1 / 3))
    assert m["MAE"] == pytest.approx(1 / 3)
    assert m["MAPE"] == pytest.approx(100 * (1 / 3) / 3)
    assert m["R2"] == pytest.approx(0.5)  # 1 - SSE/SST = 1 - 1/2


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        regression_metrics([1, 2, 3], [1, 2])


def test_markdown_table():
    df = pd.DataFrame({"RMSE": [3.14159, 2.0]}, index=pd.Index(["A", "B"], name="model"))
    text = markdown_table(df)
    lines = text.splitlines()
    assert lines[0] == "| model | RMSE |"
    assert lines[2] == "| A | 3.142 |"
    assert len(lines) == 4
