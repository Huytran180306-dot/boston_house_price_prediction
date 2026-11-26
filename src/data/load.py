"""Bước 1 – Thu thập & kiểm tra dữ liệu: đọc CSV, kiểm tra cấu trúc và chất lượng dữ liệu."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TARGET = "MEDV"

# Từ điển dữ liệu (data dictionary) – 13 đặc trưng + 1 biến mục tiêu
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "CRIM": "Tỉ lệ tội phạm bình quân đầu người theo thị trấn",
    "ZN": "Tỉ lệ đất ở được quy hoạch cho lô > 25.000 ft²",
    "INDUS": "Tỉ lệ diện tích kinh doanh phi bán lẻ (công nghiệp) của thị trấn",
    "CHAS": "Biến giả sông Charles (1 = giáp sông, 0 = không)",
    "NOX": "Nồng độ khí NO (phần mười triệu)",
    "RM": "Số phòng trung bình mỗi căn nhà",
    "AGE": "Tỉ lệ nhà có chủ được xây trước năm 1940",
    "DIS": "Khoảng cách có trọng số tới 5 trung tâm việc làm của Boston",
    "RAD": "Chỉ số khả năng tiếp cận đường cao tốc hướng tâm",
    "TAX": "Thuế tài sản trên mỗi 10.000 USD giá trị",
    "PTRATIO": "Tỉ lệ học sinh / giáo viên theo thị trấn",
    "B": "1000(Bk − 0.63)², Bk là tỉ lệ cư dân da đen (cột gây tranh cãi về đạo đức)",
    "LSTAT": "Tỉ lệ (%) dân số thu nhập thấp",
    "MEDV": "Giá trị trung vị nhà có chủ ở (nghìn USD) – BIẾN MỤC TIÊU",
}

EXPECTED_COLUMNS: list[str] = list(FEATURE_DESCRIPTIONS)
CENSORED_VALUE = 50.0  # MEDV bị chặn trên ở 50 (nghìn USD) trong dữ liệu gốc


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Đọc file CSV gốc và kiểm tra đủ 14 cột cần thiết.

    Tên cột được chuẩn hoá về chữ in hoa vì một số bản Boston Housing trên mạng dùng chữ thường
    (``crim``, ``medv``…).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")

    df = pd.read_csv(path)
    df.columns = [str(col).strip().upper() for col in df.columns]

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"File dữ liệu thiếu các cột: {missing}")

    non_numeric = [col for col in EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"Các cột phải là số nhưng không phải: {non_numeric}")

    return df[EXPECTED_COLUMNS].copy()


def data_quality_report(df: pd.DataFrame, target: str = TARGET) -> dict[str, Any]:
    """Tóm tắt chất lượng dữ liệu: kích thước, giá trị thiếu, trùng lặp, ngoại lai, độ lệch."""
    numeric = df.select_dtypes("number")
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    outliers = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()

    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "missing_values": {col: int(n) for col, n in df.isna().sum().items()},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [col for col in df.columns if df[col].nunique() <= 1],
        "censored_target_rows": int((df[target] >= CENSORED_VALUE).sum()),
        "iqr_outliers_per_column": {col: int(n) for col, n in outliers.items()},
        "skewness": {col: round(float(v), 3) for col, v in numeric.skew().items()},
        "target_summary": {
            key: round(float(value), 3) for key, value in df[target].describe().items()
        },
    }
