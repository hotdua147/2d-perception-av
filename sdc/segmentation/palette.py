"""Bảng màu cố định cho 19 lớp phân đoạn BDD100K (cùng thứ tự Cityscapes).

Thay cho bảng màu ngẫu nhiên trong notebook cũ để màu giữa các frame/lần chạy luôn nhất quán.
"""
import numpy as np

BDD100K_SEG_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
]

# Màu RGB
BDD100K_SEG_PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32],
], dtype=np.uint8)


def colorize_mask(mask: np.ndarray, bgr: bool = True) -> np.ndarray:
    """mask (H, W) nhãn 0..18 (255 = bỏ qua) -> ảnh màu (H, W, 3)."""
    palette = np.vstack([BDD100K_SEG_PALETTE, np.zeros((256 - len(BDD100K_SEG_PALETTE), 3), np.uint8)])
    color = palette[mask.astype(np.uint8)]
    return color[..., ::-1].copy() if bgr else color
