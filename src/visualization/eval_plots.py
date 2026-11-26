"""Biểu đồ đánh giá & so sánh mô hình."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models import MODEL_DISPLAY_NAMES
from src.visualization.style import AXIS, INK, INK_2, MODEL_COLORS, PRIMARY, SECONDARY, SURFACE


def _name(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def plot_learning_curve(history: Mapping[str, Sequence[float]], best_epoch: int) -> plt.Figure:
    """Đường cong học của MLP: RMSE (nghìn USD) trên tập train và validation theo epoch."""
    train = np.asarray(history["train_rmse"])
    val = np.asarray(history["val_rmse"])
    epochs = np.arange(1, len(train) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(epochs, train, color=PRIMARY, label="Train")
    ax.plot(epochs, val, color=SECONDARY, label="Validation")
    ax.axvline(best_epoch, color=INK_2, linestyle="--", linewidth=1)
    best_val = val[best_epoch - 1]
    ax.scatter(
        [best_epoch], [best_val], s=64, color=SECONDARY, edgecolor=SURFACE, linewidth=2, zorder=3
    )
    ax.annotate(
        f"Epoch tốt nhất: {best_epoch}\nval RMSE = {best_val:.2f}",
        xy=(best_epoch, best_val),
        xytext=(12, 28),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    for series, label in [(train, "Train"), (val, "Validation")]:
        ax.annotate(
            label,
            xy=(epochs[-1], series[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK_2,
            fontsize=9,
        )
    upper = np.percentile(np.concatenate([train, val]), 98)
    ax.set_ylim(0, max(upper * 1.1, best_val * 2))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (nghìn USD)")
    ax.set_title("Đường cong học của MLP (early stopping khôi phục trọng số tại epoch tốt nhất)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_predicted_vs_actual(predictions: pd.DataFrame, metrics: pd.DataFrame) -> plt.Figure:
    """Giá dự đoán so với giá thật trên tập test – mỗi mô hình một ô; điểm càng gần đường chéo càng tốt."""
    models = [c for c in predictions.columns if c != "y_true"]
    n_cols = 2
    n_rows = math.ceil(len(models) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.5, 4.8 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    y_true = predictions["y_true"]
    lo = min(y_true.min(), predictions[models].min().min()) - 2
    hi = max(y_true.max(), predictions[models].max().max()) + 2
    for ax, model in zip(axes, models):
        ax.plot([lo, hi], [lo, hi], color=AXIS, linestyle="--", linewidth=1.2)
        ax.scatter(
            y_true,
            predictions[model],
            s=22,
            color=MODEL_COLORS.get(model, PRIMARY),
            alpha=0.8,
            edgecolors=SURFACE,
            linewidths=0.6,
        )
        m = metrics.loc[model]
        ax.text(
            0.04,
            0.95,
            f"RMSE = {m['RMSE']:.2f}\nMAE = {m['MAE']:.2f}\nR² = {m['R2']:.3f}",
            transform=ax.transAxes,
            va="top",
            fontsize=9.5,
            color=INK,
        )
        ax.set_title(_name(model))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    for ax in axes[len(models) :]:
        ax.set_visible(False)
    for ax in axes[-n_cols:]:
        ax.set_xlabel("Giá thật (nghìn USD)")
    for ax in axes[::n_cols]:
        ax.set_ylabel("Giá dự đoán (nghìn USD)")
    fig.suptitle("Dự đoán vs. thực tế trên tập test (đường chéo = dự đoán hoàn hảo)")
    fig.tight_layout()
    return fig


def plot_residuals(predictions: pd.DataFrame) -> plt.Figure:
    """Phần dư (thật − dự đoán) theo giá dự đoán: phần dư nên phân tán ngẫu nhiên quanh 0."""
    models = [c for c in predictions.columns if c != "y_true"]
    n_cols = 2
    n_rows = math.ceil(len(models) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 3.9 * n_rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, model in zip(axes, models):
        residual = predictions["y_true"] - predictions[model]
        ax.axhline(0, color=AXIS, linestyle="--", linewidth=1.2)
        ax.scatter(
            predictions[model],
            residual,
            s=20,
            color=MODEL_COLORS.get(model, PRIMARY),
            alpha=0.8,
            edgecolors=SURFACE,
            linewidths=0.6,
        )
        ax.set_title(f"{_name(model)}  (độ lệch chuẩn phần dư = {residual.std():.2f})")
        ax.set_xlabel("Giá dự đoán (nghìn USD)")
    for ax in axes[::n_cols]:
        ax.set_ylabel("Phần dư (nghìn USD)")
    for ax in axes[len(models) :]:
        ax.set_visible(False)
    fig.suptitle("Phân tích phần dư trên tập test")
    fig.tight_layout()
    return fig


def plot_metric_comparison(table: pd.DataFrame) -> plt.Figure:
    """So sánh RMSE, MAE, R² trên tập test giữa các mô hình (giá trị ghi trên từng cột)."""
    order = [m for m in MODEL_DISPLAY_NAMES if m in table.index]
    labels = [
        _name(m).replace(" (", "\n(") if "(" in _name(m) else _name(m).replace(" ", "\n", 1)
        for m in order
    ]
    colors = [MODEL_COLORS[m] for m in order]
    specs = [
        ("RMSE", "RMSE (nghìn USD) – thấp hơn là tốt hơn"),
        ("MAE", "MAE (nghìn USD) – thấp hơn là tốt hơn"),
        ("R2", "R² – cao hơn là tốt hơn"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (metric, title) in zip(axes, specs):
        values = table.loc[order, metric].to_numpy(dtype=float)
        bars = ax.bar(
            range(len(order)), values, color=colors, width=0.68, edgecolor=SURFACE, linewidth=2
        )
        best = values.argmax() if metric == "R2" else values.argmin()
        for i, (bar, value) in enumerate(zip(bars, values)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.3f}" if metric == "R2" else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=INK,
                fontweight="bold" if i == best else "normal",
            )
        ax.set_xticks(range(len(order)), labels, fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(values) * 1.15 if metric != "R2" else 1.05)
    fig.suptitle("So sánh hiệu năng trên tập test (số in đậm = mô hình tốt nhất)")
    fig.tight_layout()
    return fig


def plot_cv_distribution(folds: pd.DataFrame) -> plt.Figure:
    """Phân bố RMSE qua các fold kiểm định chéo – hộp càng hẹp mô hình càng ổn định."""
    order = [m for m in MODEL_DISPLAY_NAMES if m in set(folds["model"])]
    data = [folds.loc[folds["model"] == m, "RMSE"].to_numpy() for m in order]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    box = ax.boxplot(
        data,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.5},
        whiskerprops={"color": AXIS},
        capprops={"color": AXIS},
    )
    rng = np.random.default_rng(0)
    for i, (patch, model, values) in enumerate(zip(box["boxes"], order, data), start=1):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_alpha(0.35)
        patch.set_edgecolor(MODEL_COLORS[model])
        jitter = rng.uniform(-0.08, 0.08, size=len(values))
        ax.scatter(
            np.full(len(values), i) + jitter,
            values,
            s=40,
            color=MODEL_COLORS[model],
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        ax.text(
            i + 0.3,
            np.mean(values),
            f"TB {np.mean(values):.2f}\n± {np.std(values, ddof=1):.2f}",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_xticks(range(1, len(order) + 1), [_name(m) for m in order])
    ax.set_xlim(0.5, len(order) + 0.9)
    ax.set_ylabel("RMSE (nghìn USD)")
    ax.set_title(
        f"Độ ổn định: RMSE qua {folds['fold'].nunique()} fold kiểm định chéo trên tập train"
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_permutation_importance(importance: pd.DataFrame, top_k: int = 13) -> plt.Figure:
    """Độ quan trọng hoán vị (RMSE tăng khi xáo trộn đặc trưng) – mỗi mô hình một ô, cùng thứ tự đặc trưng."""
    order = [m for m in MODEL_DISPLAY_NAMES if m in set(importance["model"])]
    feature_order = (
        importance.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=True)
        .index[-top_k:]
    )
    fig, axes = plt.subplots(
        1, len(order), figsize=(3.6 * len(order), 0.38 * len(feature_order) + 1.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    xmax = importance["importance"].max() * 1.25
    for ax, model in zip(axes, order):
        sub = importance[importance["model"] == model].set_index("feature").reindex(feature_order)
        ax.barh(
            range(len(sub)),
            sub["importance"].clip(lower=0),
            xerr=sub["importance_std"],
            color=MODEL_COLORS[model],
            height=0.7,
            edgecolor=SURFACE,
            linewidth=1.5,
            error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 0},
        )
        ax.set_yticks(range(len(sub)), sub.index)
        ax.set_xlim(0, xmax)
        ax.set_title(_name(model), fontsize=10.5)
        ax.set_xlabel("RMSE tăng thêm")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Độ quan trọng của đặc trưng (permutation importance trên tập test)")
    fig.tight_layout()
    return fig
