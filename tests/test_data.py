"""Kiểm thử bước đọc, kiểm tra, làm sạch, chia và tiền xử lý dữ liệu."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import build_preprocessor, clean_data, data_quality_report, load_raw_data, split_data
from src.data.load import EXPECTED_COLUMNS


def test_raw_data_has_expected_shape_and_columns(raw_df):
    assert raw_df.shape == (506, 14)
    assert list(raw_df.columns) == EXPECTED_COLUMNS
    assert raw_df.isna().sum().sum() == 0


def test_loader_accepts_lowercase_columns(raw_df, tmp_path):
    path = tmp_path / "lower.csv"
    raw_df.rename(columns=str.lower).to_csv(path, index=False)
    assert list(load_raw_data(path).columns) == EXPECTED_COLUMNS


def test_loader_rejects_missing_columns(raw_df, tmp_path):
    path = tmp_path / "broken.csv"
    raw_df.drop(columns=["RM"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="RM"):
        load_raw_data(path)


def test_loader_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "khong_ton_tai.csv")


def test_quality_report_detects_censored_target(raw_df):
    report = data_quality_report(raw_df)
    assert report["censored_target_rows"] == 16
    assert report["duplicate_rows"] == 0
    assert report["total_missing"] == 0


def test_clean_data_options(raw_df):
    cleaned, stats = clean_data(raw_df, "MEDV", drop_features=["B"], remove_censored_target=True)
    assert "B" not in cleaned.columns
    assert stats["censored_removed"] == 16
    assert len(cleaned) == 490
    with pytest.raises(ValueError):
        clean_data(raw_df, "MEDV", drop_features=["KHONG_CO"])


def test_split_is_disjoint_and_stratified(raw_df):
    X_train, X_test, y_train, y_test = split_data(raw_df, "MEDV", test_size=0.2, random_state=42)
    assert len(X_train) == 404 and len(X_test) == 102
    assert set(X_train.index).isdisjoint(X_test.index)
    assert "MEDV" not in X_train.columns
    # chia tầng → trung bình giá ở hai tập không chênh lệch quá lớn
    assert abs(y_train.mean() - y_test.mean()) < 2.0


def test_preprocessor_is_fit_on_train_only(raw_df):
    X_train, X_test, _, _ = split_data(raw_df, "MEDV", random_state=0)
    prep = build_preprocessor(list(X_train.columns), log_transform=["CRIM", "LSTAT"])
    Z_train = prep.fit_transform(X_train)
    Z_test = prep.transform(X_test)
    np.testing.assert_allclose(Z_train.mean(axis=0), 0, atol=1e-7)
    np.testing.assert_allclose(Z_train.std(axis=0), 1, atol=1e-7)
    # tập test được biến đổi bằng thống kê của tập train → trung bình không đúng bằng 0
    assert not np.allclose(Z_test.mean(axis=0), 0, atol=1e-3)
    # thống kê đã học khớp với tập train sau log1p
    log_scaler = prep.named_transformers_["log"].named_steps["scaler"]
    np.testing.assert_allclose(log_scaler.mean_[0], np.log1p(X_train["CRIM"]).mean())


def test_preprocessor_imputes_missing_values(raw_df):
    X = raw_df.drop(columns=["MEDV"]).copy()
    X.loc[X.index[:5], "RM"] = np.nan
    out = build_preprocessor(list(X.columns), log_transform=["LSTAT"]).fit_transform(X)
    assert not np.isnan(out).any()
    assert out.shape == (len(X), 13)


def test_preprocessor_validates_arguments():
    with pytest.raises(ValueError):
        build_preprocessor(["A", "B"], scaler="khong_hop_le")
    with pytest.raises(ValueError):
        build_preprocessor(["A", "B"], log_transform=["C"])


def test_feature_names_are_preserved(raw_df):
    X = raw_df.drop(columns=["MEDV"])
    prep = build_preprocessor(list(X.columns), log_transform=["CRIM"]).fit(X)
    names = list(prep.get_feature_names_out())
    assert sorted(names) == sorted(X.columns)
    assert isinstance(pd.Index(names), pd.Index)
