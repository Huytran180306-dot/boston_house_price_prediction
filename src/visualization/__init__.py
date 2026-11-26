"""Biểu đồ EDA và đánh giá mô hình với phong cách thống nhất."""

from src.visualization.eda_plots import (
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_features_vs_target,
    plot_standardized_boxplots,
    plot_target_correlations,
    plot_target_distribution,
)
from src.visualization.eval_plots import (
    plot_cv_distribution,
    plot_learning_curve,
    plot_metric_comparison,
    plot_permutation_importance,
    plot_predicted_vs_actual,
    plot_residuals,
)
from src.visualization.style import MODEL_COLORS, apply_style, save_figure

__all__ = [
    "MODEL_COLORS",
    "apply_style",
    "plot_correlation_heatmap",
    "plot_cv_distribution",
    "plot_feature_distributions",
    "plot_features_vs_target",
    "plot_learning_curve",
    "plot_metric_comparison",
    "plot_permutation_importance",
    "plot_predicted_vs_actual",
    "plot_residuals",
    "plot_standardized_boxplots",
    "plot_target_correlations",
    "plot_target_distribution",
    "save_figure",
]
