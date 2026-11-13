"""Suy luận DeepLabV3 từ checkpoint PyTorch (.pth) hoặc ONNX (.onnx)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
_STD = np.array(IMAGENET_STD, dtype=np.float32)


class SegmentationPredictor:
    def __init__(self, weights: str | Path, num_classes: int = 19, input_size=(512, 512), device: str = "cuda"):
        self.weights = Path(weights)
        self.input_hw = tuple(input_size)
        self.backend = self.weights.suffix.lower()
        if self.backend == ".onnx":
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") \
                else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.weights), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
        elif self.backend in (".pth", ".pt"):
            from ..utils import get_device
            from .model import build_deeplabv3, load_checkpoint

            self.device = get_device(device)
            self.model = build_deeplabv3(num_classes, pretrained_backbone=False)
            load_checkpoint(self.model, self.weights, map_location=self.device)
            self.model.to(self.device).eval()
        else:
            raise ValueError(f"Định dạng trọng số không hỗ trợ: {self.weights.suffix} (dùng .pth hoặc .onnx; "
                             "engine TensorRT xem notebooks/legacy/segmentation/convert.ipynb)")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = self.input_hw
        img = cv2.cvtColor(cv2.resize(frame_bgr, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - _MEAN) / _STD
        return img.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Trả về mask nhãn (H, W) uint8 cùng kích thước ảnh gốc."""
        x = self.preprocess(frame_bgr)
        if self.backend == ".onnx":
            logits = self.session.run(None, {self.input_name: x})[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(torch.from_numpy(x).to(self.device))["out"][0].cpu().numpy()
        mask = logits.argmax(axis=0).astype(np.uint8)
        return cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
