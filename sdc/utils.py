"""Tiện ích dùng chung: chọn thiết bị, đọc/ghi video, đo FPS."""
from __future__ import annotations

import time
from pathlib import Path

import cv2


def get_device(name: str = "cuda"):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        print("⚠️ CUDA không khả dụng, chuyển sang CPU.")
        name = "cpu"
    return torch.device(name)


def open_video(path: str | Path, output: str | Path | None = None):
    """Mở video vào (hoặc webcam nếu path là số) và tạo VideoWriter nếu cần."""
    src = int(path) if str(path).isdigit() else str(path)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được nguồn video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return cap, writer, (w, h, fps, total)


class FPSMeter:
    def __init__(self):
        self.times: list[float] = []
        self._t = 0.0

    def start(self):
        self._t = time.perf_counter()

    def stop(self) -> float:
        dt = time.perf_counter() - self._t
        self.times.append(dt)
        return 1.0 / dt if dt > 0 else 0.0

    @property
    def average(self) -> float:
        total = sum(self.times)
        return len(self.times) / total if total > 0 else 0.0


def draw_fps(image, fps: float):
    cv2.putText(image, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 2, cv2.LINE_AA)
    return image
