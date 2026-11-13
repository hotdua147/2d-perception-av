"""Vẽ kết hợp: bbox YOLO + mask phân đoạn DeepLab + làn đường SCNN (từ fusion.py)."""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.palette import colorize_mask

# Màu BGR cho từng lane ID của SCNN (1–4)
LANE_COLORS = {
    1: (255, 125, 0),
    2: (0, 255, 0),
    3: (0, 0, 255),
    4: (0, 255, 255),
}
CURRENT_LANE_COLOR = (0, 0, 255)


def overlay_yolo(image, yolo_results, color=(0, 255, 0)):
    """Vẽ bbox từ ultralytics Results. Bỏ qua nếu yolo_results là None."""
    if yolo_results is None or getattr(yolo_results, "boxes", None) is None:
        return image
    names = yolo_results.names
    for box in yolo_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls, conf = int(box.cls[0]), float(box.conf[0])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{names[cls]} {conf:.2f}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return image


def overlay_segmentation(image, seg_mask, alpha: float = 0.4):
    """Phủ mask phân đoạn 19 lớp (H, W) lên ảnh BGR."""
    if seg_mask is None:
        return image
    color = colorize_mask(seg_mask, bgr=True)
    if color.shape[:2] != image.shape[:2]:
        color = cv2.resize(color, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(image, 1 - alpha, color, alpha, 0)


def detect_current_lane(lane_mask, bottom_height_ratio: float = 0.05) -> int:
    """Lane hiện tại = nhãn lane xuất hiện nhiều nhất ở dải đáy ảnh (0 nếu không có)."""
    if lane_mask is None:
        return 0
    h = lane_mask.shape[0]
    roi = lane_mask[h - max(int(h * bottom_height_ratio), 1):, :]
    labels, counts = np.unique(roi, return_counts=True)
    pixels = {int(l): c for l, c in zip(labels, counts) if int(l) in LANE_COLORS}
    return max(pixels, key=pixels.get) if pixels else 0


def overlay_lane(image, lane_mask, current_lane_id=None, thickness: int = 2, alpha: float = 0.6):
    if lane_mask is None:
        return image
    overlay = image.copy()
    for lane_id, color in LANE_COLORS.items():
        mask = (lane_mask == lane_id).astype(np.uint8)
        if not mask.any():
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        is_cur = lane_id == current_lane_id
        cv2.drawContours(overlay, contours, -1, CURRENT_LANE_COLOR if is_cur else color,
                         thickness + 1 if is_cur else thickness)
    return cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)


def visualize_all(image_bgr, yolo_results=None, lane_mask=None, seg_mask=None,
                  seg_alpha: float = 0.4, verbose: bool = False):
    """Kết hợp mọi thứ có sẵn; thành phần nào là None thì bỏ qua."""
    out = overlay_segmentation(image_bgr.copy(), seg_mask, seg_alpha)
    out = overlay_yolo(out, yolo_results)
    current = detect_current_lane(lane_mask)
    if verbose and current:
        print(f"🚗 Lane hiện tại: {current}")
    return overlay_lane(out, lane_mask, current_lane_id=current)
