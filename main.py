"""Chạy toàn bộ quy trình học máy: dữ liệu → EDA → tiền xử lý → tinh chỉnh & huấn luyện →
đánh giá → so sánh → lưu mô hình và báo cáo.

Ví dụ:
    python main.py                 # chạy đầy đủ (~1–3 phút)
    python main.py --quick         # chạy nhanh để kiểm tra code (ít epoch, lưới nhỏ)
    python main.py --skip-eda      # bỏ qua bước vẽ biểu đồ EDA
    python main.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # vẽ và lưu file, không cần cửa sổ hiển thị

# Cho phép chạy `python main.py` từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dự đoán giá nhà Boston: so sánh MLP (PyTorch) với hồi quy truyền thống."
    )
    parser.add_argument(
        "--config", default=None, help="Đường dẫn file YAML (mặc định configs/config.yaml)"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Chạy nhanh: ít epoch, lưới tham số nhỏ"
    )
    parser.add_argument("--skip-eda", action="store_true", help="Bỏ qua bước vẽ biểu đồ EDA")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè seed trong file cấu hình")
    return parser.parse_args()


def main() -> None:
    # Console Windows mặc định có thể không hiển thị được tiếng Việt → ép UTF-8
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args()
    overrides = {"seed": args.seed} if args.seed is not None else None
    cfg = load_config(args.config, quick=args.quick, overrides=overrides)
    run_pipeline(cfg, skip_eda=args.skip_eda)


if __name__ == "__main__":
    main()
