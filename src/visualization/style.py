"""Phong cách biểu đồ thống nhất cho toàn project.

* Màu đi theo mô hình (không đổi giữa các hình) theo thứ tự cố định đã kiểm tra an toàn cho người
  mù màu: xanh dương → cam → xanh ngọc → vàng.
* Nét mảnh, lưới mờ, chữ dùng màu mực trung tính; giá trị luôn được ghi trực tiếp lên cột.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MODEL_COLORS: dict[str, str] = {
    "mlp": "#257de0",  # blue
    "linear_regression": "#f47230",  # orange
    "decision_tree": "#00b894",  # aqua
    "random_forest": "#f2a600",  # yellow
}
PRIMARY = "#257de0"  # màu cho biểu đồ một chuỗi dữ liệu
SECONDARY = "#f47230"
POSITIVE = "#1b64be"  # tương quan dương
NEGATIVE = "#dc3c3d"  # tương quan âm

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

# Thang phân kỳ xanh ↔ xám ↔ đỏ cho ma trận tương quan (điểm giữa 0 là xám trung tính)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f08a8b", "#b3282a"]
)


def apply_style() -> None:
    """Áp dụng rcParams chung (gọi một lần trước khi vẽ)."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "sans-serif"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "legend.labelcolor": INK_2,
            "lines.linewidth": 2.0,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
        }
    )


def save_figure(fig: plt.Figure, path: str | Path, close: bool = True) -> Path:
    """Lưu hình ra file PNG (tự tạo thư mục) và đóng hình để giải phóng bộ nhớ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if close:
        plt.close(fig)
    return path
