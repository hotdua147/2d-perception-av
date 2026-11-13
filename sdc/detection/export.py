"""Xuất YOLOv8 sang ONNX / TensorRT FP16 (chuyển từ convert_FP16.ipynb)."""
from __future__ import annotations

from ..config import resolve_path


def export(cfg: dict, weights: str | None = None, formats=("onnx", "engine"), half: bool = True) -> list[str]:
    from ultralytics import YOLO

    det = cfg["detection"]
    weights = resolve_path(weights or det["benchmark"]["models"]["PyTorch (.pt)"])
    outs = []
    for fmt in formats:
        print(f"⚙️ Xuất {weights.name} -> {fmt} (half={half})...")
        model = YOLO(str(weights))
        outs.append(model.export(format=fmt, half=half, imgsz=det["imgsz"], device=0))
        print(f"✅ {outs[-1]}")
    return outs
