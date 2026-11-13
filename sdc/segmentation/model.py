"""Khởi tạo DeepLabV3-ResNet50, freeze/unfreeze backbone, nạp checkpoint.

Kiến trúc giữ đúng như notebook train.ipynb cũ (thay ``classifier[4]``), nên các
checkpoint đã huấn luyện (vd. best_model_73.pth) nạp được trực tiếp.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50


def build_deeplabv3(num_classes: int, pretrained_backbone: bool = True, use_aux: bool = False) -> nn.Module:
    weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained_backbone else None
    # torchvision yêu cầu aux_loss=True khi dùng weights pretrained
    model = deeplabv3_resnet50(weights=weights, aux_loss=True if weights else use_aux)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    if not use_aux:
        model.aux_classifier = None
    elif model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False


def unfreeze_layers(model: nn.Module, layers) -> None:
    for name, module in model.backbone.named_children():
        trainable = name in layers
        for p in module.parameters():
            p.requires_grad = trainable
        if trainable:
            print(f"🔓 Unfroze {name}")


def load_checkpoint(model: nn.Module, ckpt_path, map_location="cpu") -> dict:
    ckpt = torch.load(ckpt_path, map_location=map_location)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if getattr(model, "aux_classifier", None) is None:
        state = {k: v for k, v in state.items() if not k.startswith("aux_classifier")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"🟡 Thiếu {len(missing)} key khi nạp checkpoint (vd. {missing[:3]})")
    if unexpected:
        print(f"🟡 Bỏ qua {len(unexpected)} key thừa (vd. {unexpected[:3]})")
    return ckpt if isinstance(ckpt, dict) else {}


def build_from_config(cfg: dict) -> nn.Module:
    seg = cfg["segmentation"]
    return build_deeplabv3(
        num_classes=seg["dataset"]["num_classes"],
        pretrained_backbone=seg["model"].get("pretrained_backbone", True),
        use_aux=seg["model"].get("use_aux", False),
    )
