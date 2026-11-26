"""Biểu đồ khám phá dữ liệu (EDA)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.style import (
    AXIS,
    DIVERGING_CMAP,
    INK,
    INK_2,
    NEGATIVE,
    POSITIVE,
    PRIMARY,
    SECONDARY,
    SURFACE,
)


def plot_target_distribution(df: pd.DataFrame, target: str = "MEDV") -> plt.Figure:
    """Phân phối biến mục tiêu: histogram (kèm trung bình, trung vị) và boxplot."""
    y = df[target]
    fig, (ax_hist, ax_box) = plt.subplots(
        2, 1, figsize=(9, 5.2), gridspec_kw={"height_ratios": [4, 1]}, sharex=True
    )
    ax_hist.hist(y, bins=30, color=PRIMARY, edgecolor=SURFACE, linewidth=1.5)
    for value, label, style in [(y.mean(), "Trung bình", "--"), (y.median(), "Trung vị", ":")]:
        ax_hist.axvline(
            value, color=INK, linestyle=style, linewidth=1.4, label=f"{label} = {value:.1f}"
        )
    ax_hist.legend(loc="upper right")
    n_cap = int((y >= 50).sum())
    if n_cap:
        ax_hist.annotate(
            f"{n_cap} căn bị chặn ở 50",
            xy=(50, n_cap),
            xytext=(-10, 25),
            textcoords="offset points",
            ha="right",
            color=INK_2,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8},
        )
    ax_hist.set_ylabel("Số căn nhà")
    ax_hist.set_title(f"Phân phối giá nhà {target} (nghìn USD) – độ lệch = {y.skew():.2f}")

    ax_box.boxplot(
        y,
        orientation="horizontal",
        widths=0.6,
        patch_artist=True,
        boxprops={"facecolor": "#cce3fd", "edgecolor": PRIMARY},
        medianprops={"color": INK, "linewidth": 1.5},
        whiskerprops={"color": AXIS},
        capprops={"color": AXIS},
        flierprops={
            "marker": "o",
            "markersize": 4,
            "markerfacecolor": SECONDARY,
            "markeredgecolor": SURFACE,
        },
    )
    ax_box.set_yticks([])
    ax_box.grid(axis="y", visible=False)
    ax_box.set_xlabel(f"{target} (nghìn USD)")
    fig.tight_layout()
    return fig


def plot_feature_distributions(df: pd.DataFrame, features: Sequence[str]) -> plt.Figure:
    """Histogram của từng đặc trưng (ghi độ lệch – skewness – trên tiêu đề)."""
    n_cols = 4
    n_rows = math.ceil(len(features) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 2.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, features):
        ax.hist(df[col], bins=25, color=PRIMARY, edgecolor=SURFACE, linewidth=1)
        ax.set_title(f"{col}  (skew = {df[col].skew():.2f})", fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes[len(features) :]:
        ax.set_visible(False)
    fig.suptitle("Phân phối các đặc trưng đầu vào", y=1.0)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Ma trận tương quan Pearson (tam giác dưới), thang màu phân kỳ có tâm tại 0."""
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    data = np.ma.masked_where(mask, corr.values)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(data, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            value = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=SURFACE if abs(value) > 0.6 else INK,
            )
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.columns)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("Hệ số tương quan Pearson", color=INK_2)
    ax.set_title("Ma trận tương quan giữa các biến")
    fig.tight_layout()
    return fig


def plot_target_correlations(df: pd.DataFrame, target: str = "MEDV") -> plt.Figure:
    """Tương quan của từng đặc trưng với biến mục tiêu, sắp xếp theo độ lớn."""
    corr = df.corr(numeric_only=True)[target].drop(target)
    corr = corr.reindex(corr.abs().sort_values().index)
    colors = [POSITIVE if v > 0 else NEGATIVE for v in corr.values]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(corr.index, corr.values, color=colors, height=0.65, edgecolor=SURFACE, linewidth=2)
    ax.axvline(0, color=AXIS, linewidth=1)
    for i, value in enumerate(corr.values):
        ax.text(
            value + (0.02 if value >= 0 else -0.02),
            i,
            f"{value:+.2f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(-1, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Tương quan Pearson với {target}")
    ax.set_title("Đặc trưng nào liên quan mạnh nhất tới giá nhà?  (xanh: dương, đỏ: âm)")
    fig.tight_layout()
    return fig


def plot_features_vs_target(
    df: pd.DataFrame, features: Sequence[str], target: str = "MEDV"
) -> plt.Figure:
    """Biểu đồ phân tán đặc trưng – giá nhà, kèm đường xu hướng bậc 2 để thấy quan hệ phi tuyến."""
    n_cols = 3
    n_rows = math.ceil(len(features) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.6 * n_rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, features):
        x, y = df[col].to_numpy(dtype=float), df[target].to_numpy(dtype=float)
        ax.scatter(x, y, s=14, color=PRIMARY, alpha=0.55, edgecolors="none")
        coeffs = np.polyfit(x, y, deg=2)
        grid = np.linspace(x.min(), x.max(), 200)
        ax.plot(grid, np.polyval(coeffs, grid), color=INK, linewidth=1.6)
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{col}  (r = {r:+.2f})", fontsize=10.5)
        ax.set_xlabel(col)
    for ax in axes[::n_cols]:
        ax.set_ylabel(f"{target} (nghìn USD)")
    for ax in axes[len(features) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Quan hệ giữa các đặc trưng quan trọng và giá nhà (đường đen: xu hướng bậc 2)", y=1.0
    )
    fig.tight_layout()
    return fig


def plot_standardized_boxplots(df: pd.DataFrame, features: Sequence[str]) -> plt.Figure:
    """Boxplot các đặc trưng sau khi chuẩn hoá z-score để so sánh mức độ ngoại lai trên cùng thang đo."""
    z = (df[list(features)] - df[list(features)].mean()) / df[list(features)].std()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.boxplot(
        [z[col] for col in features],
        tick_labels=list(features),
        widths=0.6,
        patch_artist=True,
        boxprops={"facecolor": "#cce3fd", "edgecolor": PRIMARY},
        medianprops={"color": INK, "linewidth": 1.5},
        whiskerprops={"color": AXIS},
        capprops={"color": AXIS},
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": SECONDARY,
            "markeredgecolor": SURFACE,
        },
    )
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylabel("Giá trị chuẩn hoá (z-score)")
    ax.set_title(
        "Phát hiện ngoại lai: boxplot các đặc trưng đã chuẩn hoá (chấm cam = ngoại lai theo IQR)"
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig
