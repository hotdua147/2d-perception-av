import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss có trọng số lớp, bỏ qua pixel ignore_index."""

    def __init__(self, alpha=None, gamma: float = 2.0, ignore_index: int = 255):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha,
                             ignore_index=self.ignore_index, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        mask = targets != self.ignore_index
        if mask.sum() == 0:
            return focal.sum() * 0.0
        return focal[mask].mean()
