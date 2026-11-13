"""Đọc cấu hình YAML chung và quy đổi đường dẫn về thư mục gốc dự án."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def resolve_path(p: str | Path | None) -> Path | None:
    """Đường dẫn tương đối -> tuyệt đối theo PROJECT_ROOT."""
    if p in (None, ""):
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def resolve_weights(p: str | Path | None) -> str | None:
    """Như resolve_path, nhưng nếu file không tồn tại và chỉ là tên (vd. 'yolov8m.pt')
    thì trả nguyên tên để Ultralytics tự tải trọng số chính thức."""
    if p in (None, ""):
        return None
    full = resolve_path(p)
    if full.exists() or Path(str(p)).parent != Path("."):
        return str(full)
    return str(p)


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Ghi đè dạng ``segmentation.training.epochs=50``."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override không hợp lệ (cần key=value): {item}")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    path = resolve_path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return apply_overrides(cfg, overrides)
