"""Bước 3–5 – Làm sạch, chia train/test và xây dựng bộ tiền xử lý (feature engineering + chuẩn hoá).

Nguyên tắc chống rò rỉ dữ liệu (data leakage): bộ tiền xử lý chỉ được ``fit`` trên tập train
(hoặc trên từng fold train khi kiểm định chéo) vì nó luôn nằm *bên trong* ``sklearn.Pipeline``
cùng với mô hình.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler

from src.data.load import CENSORED_VALUE

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def clean_data(
    df: pd.DataFrame,
    target: str,
    drop_features: Sequence[str] = (),
    remove_censored_target: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Làm sạch dữ liệu: bỏ dòng trùng, dòng thiếu nhãn, (tuỳ chọn) dòng MEDV bị chặn và cột bị loại.

    Returns:
        (DataFrame đã làm sạch, thống kê số dòng/cột đã loại).
    """
    stats = {"rows_before": int(len(df))}
    out = df.drop_duplicates()
    stats["duplicates_removed"] = stats["rows_before"] - int(len(out))

    n = len(out)
    out = out.dropna(subset=[target])
    stats["missing_target_removed"] = n - int(len(out))

    n = len(out)
    if remove_censored_target:
        out = out[out[target] < CENSORED_VALUE]
    stats["censored_removed"] = n - int(len(out))

    unknown = [col for col in drop_features if col not in out.columns]
    if unknown:
        raise ValueError(f"drop_features chứa cột không tồn tại: {unknown}")
    if target in drop_features:
        raise ValueError("Không thể loại bỏ biến mục tiêu.")
    out = out.drop(columns=list(drop_features))
    stats["features_dropped"] = len(drop_features)
    stats["rows_after"] = int(len(out))
    return out.reset_index(drop=True), stats


def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    stratify_bins: int | None = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Chia train/test. Với hồi quy, chia tầng theo các khoảng phân vị của biến mục tiêu để hai tập
    có phân phối giá tương tự nhau (quan trọng khi dữ liệu nhỏ như Boston: 506 dòng)."""
    X = df.drop(columns=[target])
    y = df[target]
    strata = None
    if stratify_bins and stratify_bins > 1:
        strata = pd.qcut(y, q=stratify_bins, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strata
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    feature_names: Sequence[str],
    log_transform: Sequence[str] = (),
    imputer_strategy: str = "median",
    scaler: str = "standard",
) -> ColumnTransformer:
    """Tạo bộ tiền xử lý:

    * cột trong ``log_transform``: điền thiếu → ``log1p`` (giảm độ lệch phải) → chuẩn hoá
    * các cột còn lại: điền thiếu → chuẩn hoá

    Đầu ra gồm các cột log trước rồi tới các cột còn lại; tên cột lấy bằng ``get_feature_names_out()``.
    """
    if scaler not in SCALERS:
        raise ValueError(f"scaler phải là một trong {list(SCALERS)}, nhận được '{scaler}'")
    log_cols = [col for col in feature_names if col in set(log_transform)]
    unknown = sorted(set(log_transform) - set(feature_names))
    if unknown:
        raise ValueError(f"log_transform chứa cột không tồn tại: {unknown}")
    other_cols = [col for col in feature_names if col not in log_cols]

    transformers = []
    if log_cols:
        transformers.append(
            (
                "log",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy=imputer_strategy)),
                        (
                            "log1p",
                            FunctionTransformer(
                                np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one"
                            ),
                        ),
                        ("scaler", SCALERS[scaler]()),
                    ]
                ),
                log_cols,
            )
        )
    if other_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy=imputer_strategy)),
                        ("scaler", SCALERS[scaler]()),
                    ]
                ),
                other_cols,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
