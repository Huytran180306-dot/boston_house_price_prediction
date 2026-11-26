"""Tiện ích dùng chung: cố định seed, logging, đo thời gian, lưu JSON, thông tin môi trường."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

LOGGER_NAME = "boston"


def set_seed(seed: int = 42, torch_num_threads: int | None = 1) -> None:
    """Cố định mọi nguồn ngẫu nhiên (python, numpy, torch) để kết quả tái lập được."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch_num_threads:
            torch.set_num_threads(int(torch_num_threads))
    except ImportError:  # pragma: no cover - torch luôn có trong requirements
        pass


def get_logger(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Tạo logger ghi ra màn hình (và ra file nếu có `log_file`)."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Đo thời gian chạy: ``with timer() as t: ...`` rồi đọc ``t["seconds"]``."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def save_json(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_to_serializable)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def environment_info() -> dict[str, str]:
    """Phiên bản Python và các thư viện chính (ghi vào báo cáo để tái lập)."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "sklearn", "torch", "matplotlib", "seaborn"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "?")
        except ImportError:  # pragma: no cover
            info[name] = "not installed"
    return info
