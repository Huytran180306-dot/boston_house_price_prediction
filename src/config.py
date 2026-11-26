"""Đọc cấu hình thí nghiệm từ file YAML và chuẩn hoá đường dẫn."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Gộp đệ quy `updates` vào bản sao của `base` (dict lồng nhau được gộp, giá trị khác bị ghi đè)."""
    result = copy.deepcopy(base)
    for key, value in (updates or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Đổi đường dẫn tương đối (tính từ gốc project) thành đường dẫn tuyệt đối."""
    path = Path(path)
    return path if path.is_absolute() else (root / path)


def load_config(
    path: str | Path | None = None,
    quick: bool = False,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Đọc file cấu hình.

    Args:
        path: đường dẫn file YAML (mặc định ``configs/config.yaml``).
        quick: nếu True, áp dụng mục ``quick_mode`` (ít epoch, lưới nhỏ) để chạy thử nhanh.
        overrides: dict ghi đè thêm (ví dụ trong unit test).

    Returns:
        dict cấu hình, trong đó mọi mục ``paths`` đã là đường dẫn tuyệt đối dạng ``str``.
    """
    config_path = resolve_path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    quick_cfg = cfg.pop("quick_mode", {}) or {}
    if quick:
        cfg = deep_update(cfg, quick_cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)

    cfg["paths"] = {key: str(resolve_path(value)) for key, value in cfg["paths"].items()}
    cfg["quick"] = quick
    return cfg
