"""Bọc YOLO của Ultralytics: dùng chung cho .pt / .onnx / .engine.

Ultralytics tự giải mã đầu ra cho cả ONNX và TensorRT, nên không cần viết
post-process thủ công như các cell ONNXRuntime/PyCUDA trong notebook cũ.
"""
from __future__ import annotations

from pathlib import Path


class DetectionPredictor:
    def __init__(self, weights: str | Path, imgsz: int = 640, conf: float = 0.25, device: str = "cuda"):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.imgsz, self.conf = imgsz, conf
        self.device = device
        try:
            import torch

            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
        except ImportError:
            self.device = "cpu"

    def predict(self, frame_bgr):
        """Nhận ảnh BGR (OpenCV) -> ultralytics Results."""
        return self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf,
                                  device=self.device, verbose=False)[0]
