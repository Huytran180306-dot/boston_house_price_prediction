"""Các mô hình hồi quy truyền thống của scikit-learn và danh mục (registry) toàn bộ mô hình."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.models.mlp import TorchMLPRegressor

# Thứ tự cố định: dùng cho bảng, biểu đồ và màu sắc (màu đi theo mô hình, không đổi giữa các hình)
MODEL_ORDER: list[str] = ["mlp", "linear_regression", "decision_tree", "random_forest"]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mlp": "MLP (PyTorch)",
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

MODEL_CLASSES: dict[str, type[BaseEstimator]] = {
    "mlp": TorchMLPRegressor,
    "linear_regression": LinearRegression,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
}


def create_model(name: str, params: dict[str, Any] | None = None) -> BaseEstimator:
    """Khởi tạo mô hình theo tên trong ``MODEL_CLASSES`` với tham số cố định ``params``."""
    if name not in MODEL_CLASSES:
        raise ValueError(f"Mô hình '{name}' không hỗ trợ. Chọn một trong {list(MODEL_CLASSES)}")
    return MODEL_CLASSES[name](**(params or {}))


def get_traditional_models(models_cfg: dict[str, Any] | None = None) -> dict[str, BaseEstimator]:
    """Trả về 3 mô hình truyền thống (Linear Regression, Decision Tree, Random Forest)."""
    models_cfg = models_cfg or {}
    return {
        name: create_model(name, models_cfg.get(name, {}).get("params"))
        for name in MODEL_ORDER
        if name != "mlp" and models_cfg.get(name, {}).get("enabled", True)
    }


def enabled_models(models_cfg: dict[str, Any]) -> list[str]:
    """Danh sách tên mô hình được bật trong cấu hình, theo thứ tự cố định ``MODEL_ORDER``."""
    return [name for name in MODEL_ORDER if models_cfg.get(name, {}).get("enabled", True)]
