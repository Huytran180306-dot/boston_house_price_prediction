"""Cấu hình chung cho pytest."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # không mở cửa sổ khi vẽ trong test

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import load_raw_data  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def raw_df(cfg):
    return load_raw_data(cfg["paths"]["raw_data"])


@pytest.fixture
def linear_data() -> tuple[np.ndarray, np.ndarray]:
    """Dữ liệu tổng hợp y = Xw + nhiễu nhỏ để kiểm tra mô hình học được quan hệ đơn giản."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    y = X @ np.array([1.5, -2.0, 0.5, 0.0, 3.0]) + rng.normal(scale=0.1, size=300)
    return X, y.astype(np.float32)
