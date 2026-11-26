"""Đánh giá và so sánh mô hình."""

from src.evaluation.compare import (
    build_comparison_table,
    cross_validate_models,
    evaluate_on_test,
    markdown_table,
    permutation_importance_frame,
)
from src.evaluation.metrics import METRIC_INFO, regression_metrics

__all__ = [
    "METRIC_INFO",
    "build_comparison_table",
    "cross_validate_models",
    "evaluate_on_test",
    "markdown_table",
    "permutation_importance_frame",
    "regression_metrics",
]
