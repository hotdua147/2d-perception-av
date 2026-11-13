"""Huấn luyện YOLOv8m 2 giai đoạn (chuyển từ train_yolo.ipynb)."""
from __future__ import annotations

from pathlib import Path

from ..config import resolve_path, resolve_weights
from .data import build_data_yaml


def _train_phase(weights, cfg: dict, phase: str, resume: bool = False) -> Path:
    from ultralytics import YOLO

    det = cfg["detection"]
    tcfg = det["training"]
    pcfg = tcfg[phase]
    project = resolve_path(tcfg["project"])
    model = YOLO(str(weights))
    if resume:
        model.train(resume=True)
    else:
        model.train(
            data=str(build_data_yaml(cfg)), epochs=pcfg["epochs"], imgsz=det["imgsz"],
            batch=tcfg["batch"], device=cfg.get("device", "cuda"), workers=tcfg["workers"],
            amp=tcfg["amp"], lr0=pcfg["lr0"], optimizer=tcfg["optimizer"], augment=tcfg["augment"],
            freeze=pcfg["freeze"], name=pcfg["name"], project=str(project), exist_ok=True,
        )
    return project / pcfg["name"] / "weights"


def train(cfg: dict, phase: str = "all", resume: bool = False) -> None:
    """phase: 'phase1' (freeze backbone) | 'phase2' (fine-tune toàn bộ) | 'all'."""
    det = cfg["detection"]
    project = resolve_path(det["training"]["project"])

    if phase in ("phase1", "all"):
        w = project / det["training"]["phase1"]["name"] / "weights" / "last.pt" if resume \
            else resolve_weights(det["base_weights"])
        out = _train_phase(w, cfg, "phase1", resume)
        print(f"✅ Phase 1 xong: {out}")

    if phase in ("phase2", "all"):
        if resume:
            w = project / det["training"]["phase2"]["name"] / "weights" / "last.pt"
        else:
            w = project / det["training"]["phase1"]["name"] / "weights" / "best.pt"
            if not w.exists():
                raise FileNotFoundError(f"Chưa có trọng số phase 1: {w}. Hãy chạy phase1 trước.")
        out = _train_phase(w, cfg, "phase2", resume)
        print(f"✅ Phase 2 xong: {out}")
