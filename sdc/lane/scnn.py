"""Bọc mô hình SCNN để trả về lane mask (H, W) với nhãn 0..4.

SCNN gốc: https://github.com/XingangPan/SCNN (Pan et al., AAAI 2018, Lua Torch).
Dự án dùng bản PyTorch https://github.com/harryhan618/SCNN_Pytorch — clone vào
``third_party/SCNN_Pytorch`` (hoặc sửa ``lane.scnn_repo`` trong config).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


class SCNNLaneDetector:
    def __init__(self, scnn_repo: str | Path, checkpoint: str | Path, input_size=(800, 288),
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), device: str = "cuda",
                 use_exist: bool = True):
        import torch

        from ..utils import get_device

        repo = Path(scnn_repo).resolve()
        if not repo.exists():
            raise FileNotFoundError(f"Không thấy SCNN repo tại {repo}. Clone: git clone https://github.com/harryhan618/SCNN_Pytorch.git "
                                    f"third_party/SCNN_Pytorch (xem third_party/README.md)")
        # Cần cả thư mục repo trên sys.path: utils/transforms/data_augmentation.py của repo
        # dùng import tuyệt đối `from utils.transforms.transforms import ...`.
        # Hỗ trợ cả 2 cách đặt: third_party/SCNN_Pytorch/{model.py,...} hoặc chứa package SCNN_Pytorch
        for p in (repo.parent, repo):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        try:
            from SCNN_Pytorch.model import SCNN
            from SCNN_Pytorch.utils.transforms import Compose, Normalize, ToTensor
        except ImportError:
            from model import SCNN  # type: ignore
            from utils.transforms import Compose, Normalize, ToTensor  # type: ignore

        self.torch = torch
        self.device = get_device(device)
        self.input_size = tuple(input_size)  # (W, H)
        self.use_exist = use_exist
        # Dùng đúng transform của repo SCNN như notebook gốc
        self.to_net = Compose(ToTensor(), Normalize(mean=tuple(mean), std=tuple(std)))

        self.model = SCNN(input_size=self.input_size, pretrained=False)
        ckpt = torch.load(str(checkpoint), map_location=self.device)
        self.model.load_state_dict(ckpt.get("net", ckpt))
        self.model.to(self.device).eval()

    def predict(self, frame_bgr: np.ndarray):
        """Trả về (lane_mask (H, W) uint8 0..4, exist [4 x 0/1])."""
        torch = self.torch
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, self.input_size)
        x = self.to_net({"img": img})["img"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            seg_pred, exist_pred = self.model(x)[:2]
        mask = seg_pred[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
        exist = (exist_pred[0].cpu().numpy() > 0.5).astype(int).tolist()
        if self.use_exist:  # như demo_test.py: chỉ giữ lane có xác suất tồn tại > 0.5
            for i, e in enumerate(exist):
                if not e:
                    mask[mask == i + 1] = 0
        h, w = frame_bgr.shape[:2]
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST), exist
