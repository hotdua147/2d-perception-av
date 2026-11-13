"""Huấn luyện DeepLabV3 trên BDD100K (chuyển từ notebook scripts/train.ipynb)."""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import resolve_path
from ..utils import get_device
from .dataset import BDD100KSegDataset, build_transforms
from .losses import FocalLoss
from .metrics import validate
from .model import build_from_config, freeze_backbone, load_checkpoint, unfreeze_layers
from .palette import BDD100K_SEG_CLASSES


def _make_optimizer(model, tcfg):
    params = [p for p in model.parameters() if p.requires_grad]
    if tcfg.get("optimizer", "adam").lower() == "adamw":
        return torch.optim.AdamW(params, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    return torch.optim.Adam(params, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])


def _make_scheduler(optimizer, tcfg, last_epoch=-1):
    kind = tcfg.get("scheduler")
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    return None


def train(cfg: dict) -> None:
    seg = cfg["segmentation"]
    dcfg, mcfg, tcfg = seg["dataset"], seg["model"], seg["training"]
    device = get_device(cfg.get("device", "cuda"))
    num_classes, ignore_index = dcfg["num_classes"], dcfg["ignore_index"]
    root = resolve_path(dcfg["root"])

    # --- Data ---
    train_tf, val_tf = build_transforms(tuple(dcfg["image_size"]))
    train_ds = BDD100KSegDataset(root / "images" / "train", root / "labels" / "train", train_tf)
    val_ds = BDD100KSegDataset(root / "images" / "val", root / "labels" / "val", val_tf)
    dl = seg["dataloader"]
    train_loader = DataLoader(train_ds, batch_size=dl["batch_size"], shuffle=dl["shuffle"],
                              num_workers=dl["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=dl["num_workers"], pin_memory=True)
    print(f"📦 Train: {len(train_ds)} ảnh | Val: {len(val_ds)} ảnh")

    # --- Model & loss ---
    model = build_from_config(cfg).to(device)
    unfreeze_epoch = mcfg.get("unfreeze_epoch", 20)
    layers = mcfg.get("unfreeze_layers", ["layer3", "layer4"])
    if mcfg.get("freeze_backbone", True):
        freeze_backbone(model)
        print(f"🔒 Backbone bị freeze trong {unfreeze_epoch} epoch đầu.")

    weights_path = resolve_path(dcfg.get("class_weights"))
    class_weights = None
    if weights_path and weights_path.exists():
        class_weights = torch.tensor(np.load(weights_path), dtype=torch.float32, device=device)
    criterion = FocalLoss(alpha=class_weights, gamma=tcfg.get("focal_gamma", 2.0), ignore_index=ignore_index)

    # --- Resume ---
    save_dir = resolve_path(tcfg.get("save_dir", "runs/segmentation"))
    os.makedirs(save_dir, exist_ok=True)
    start_epoch, best_miou = 0, 0.0
    resume = resolve_path(tcfg.get("resume_from"))
    if resume:
        ckpt = load_checkpoint(model, resume, map_location=device)
        start_epoch = ckpt.get("epoch", -1) + 1
        best_miou = ckpt.get("best_miou", 0.0)
        print(f"✅ Tiếp tục từ epoch {start_epoch}")
        if mcfg.get("freeze_backbone", True) and start_epoch >= unfreeze_epoch:
            unfreeze_layers(model, layers)

    optimizer = _make_optimizer(model, tcfg)
    scheduler = _make_scheduler(optimizer, tcfg)
    if scheduler:
        for _ in range(start_epoch):
            scheduler.step()

    log_path = save_dir / "train_log.txt"
    for epoch in range(start_epoch, tcfg["epochs"]):
        if mcfg.get("freeze_backbone", True) and epoch == unfreeze_epoch and epoch > 0:
            print(f"🔓 Mở khóa {layers} tại epoch {epoch}")
            unfreeze_layers(model, layers)
            optimizer = _make_optimizer(model, tcfg)
            scheduler = _make_scheduler(optimizer, tcfg)
            if scheduler:
                for _ in range(epoch):
                    scheduler.step()

        model.train()
        running = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{tcfg['epochs']}]")
        for images, masks in loop:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images)["out"], masks)
            loss.backward()
            optimizer.step()
            running += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running / max(len(train_loader), 1)
        miou, acc = validate(model, val_loader, device, num_classes, ignore_index, BDD100K_SEG_CLASSES)
        print(f"\nEpoch [{epoch + 1}] - Loss: {avg_loss:.4f}, Val mIoU: {miou:.4f}, Pixel Acc: {acc:.4f}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}, Val mIoU = {miou:.4f}, Acc = {acc:.4f}\n")

        if scheduler:
            scheduler.step()

        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_miou": max(best_miou, miou)}
        torch.save(state, save_dir / "last_model.pth")
        if miou > best_miou:
            best_miou = miou
            torch.save(state, save_dir / "best_model.pth")
            print(f"🌟 Lưu best model tại epoch {epoch + 1} (mIoU={best_miou:.4f})")

    print("🎉 Huấn luyện xong!")
