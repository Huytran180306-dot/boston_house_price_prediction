"""Bước triển khai – dùng mô hình đã huấn luyện để dự đoán giá nhà cho dữ liệu mới.

Chạy ``python main.py`` trước để tạo thư mục ``models/``. Sau đó:

    python -m src.predict --input data/sample/new_houses.csv                  # mô hình tốt nhất
    python -m src.predict --input data/sample/new_houses.csv --model mlp      # chọn mô hình
    python -m src.predict --input data/sample/new_houses.csv --model all      # cả 4 mô hình
    python -m src.predict --input data/sample/new_houses.csv --output reports/predictions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.models import MODEL_DISPLAY_NAMES
from src.utils import load_json


def load_model(name: str, models_dir: str | Path):
    """Nạp pipeline (tiền xử lý + mô hình) đã lưu bằng joblib."""
    path = Path(models_dir) / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có mô hình '{path}'. Hãy chạy `python main.py` trước.")
    return joblib.load(path)


def prepare_input(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Chuẩn hoá tên cột, kiểm tra đủ đặc trưng và sắp đúng thứ tự như lúc huấn luyện."""
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Dữ liệu đầu vào thiếu các cột: {missing}")
    return df[features].astype(float)


def predict(
    df: pd.DataFrame, model_name: str = "best", models_dir: str | Path | None = None
) -> pd.DataFrame:
    """Dự đoán MEDV (nghìn USD) cho từng dòng của ``df``.

    Returns:
        DataFrame gồm dữ liệu đầu vào + một cột dự đoán cho mỗi mô hình được chọn.
    """
    models_dir = Path(models_dir or load_config()["paths"]["models_dir"])
    metadata = load_json(models_dir / "metadata.json")
    features = metadata["features"]
    if model_name == "best":
        names = [metadata["best_model"]]
    elif model_name == "all":
        names = list(metadata["model_files"])
    else:
        names = [model_name]

    X = prepare_input(df, features)
    result = X.copy()
    for name in names:
        y_pred = np.asarray(load_model(name, models_dir).predict(X), dtype=float)
        result[f"pred_{name}"] = y_pred.round(2)
    return result


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Dự đoán giá nhà Boston bằng mô hình đã huấn luyện."
    )
    parser.add_argument(
        "--input", required=True, help="File CSV chứa 13 đặc trưng (có thể có cột MEDV)"
    )
    parser.add_argument(
        "--model",
        default="best",
        choices=["best", "all", *MODEL_DISPLAY_NAMES],
        help="Mô hình dùng để dự đoán (mặc định: mô hình tốt nhất theo kiểm định chéo)",
    )
    parser.add_argument(
        "--models-dir", default=None, help="Thư mục chứa mô hình (mặc định models/)"
    )
    parser.add_argument("--output", default=None, help="Lưu kết quả ra file CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result = predict(df, args.model, args.models_dir)
    original_cols = {str(c).strip().upper(): c for c in df.columns}
    if "MEDV" in original_cols:  # nếu file có sẵn giá thật thì in kèm để đối chiếu
        result["MEDV_thuc_te"] = df[original_cols["MEDV"]].to_numpy()

    show_cols = [c for c in result.columns if c.startswith("pred_") or c == "MEDV_thuc_te"]
    print("\nGiá nhà dự đoán (nghìn USD):")
    print(result[show_cols].to_string())
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"\nĐã lưu kết quả vào {args.output}")


if __name__ == "__main__":
    main()
