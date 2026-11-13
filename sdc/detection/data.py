"""Chuẩn bị dữ liệu YOLO: tạo data yaml, chuyển nhãn BDD100K JSON -> YOLO txt, resize ảnh."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import yaml
from PIL import Image

from ..config import resolve_path
from . import BDD100K_DET_CLASSES

CLASS_MAP = {name: i for i, name in enumerate(BDD100K_DET_CLASSES)}


def build_data_yaml(cfg: dict) -> Path:
    """Sinh file data yaml cho Ultralytics với `path` tuyệt đối (không còn hard-code /home/...)."""
    dcfg = cfg["detection"]["dataset"]
    with open(resolve_path(dcfg["data_template"]), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["path"] = str(resolve_path(dcfg["root"]))
    out = resolve_path(cfg.get("runs_dir", "runs")) / "_generated" / "bdd100k_yolo.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return out


def _xyxy_to_yolo(size, box):
    w_img, h_img = size
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2 / w_img, (y1 + y2) / 2 / h_img, (x2 - x1) / w_img, (y2 - y1) / h_img)


def convert_json_to_yolo(json_folder, image_folder, label_folder, class_map=CLASS_MAP) -> int:
    """Chuyển nhãn BDD100K (list JSON, box2d) sang định dạng YOLO."""
    os.makedirs(label_folder, exist_ok=True)
    n = 0
    for jf in sorted(f for f in os.listdir(json_folder) if f.endswith(".json")):
        with open(os.path.join(json_folder, jf), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        for item in data:
            image_path = os.path.join(image_folder, item["name"])
            if not os.path.exists(image_path):
                print(f"⚠️ Ảnh {item['name']} không có trong {image_folder}")
                continue
            with Image.open(image_path) as img:
                size = img.size
            lines = []
            for obj in item.get("labels") or []:
                box = obj.get("box2d")
                name = obj.get("category", "").lower().strip()
                if box is None or name not in class_map:
                    continue
                xc, yc, bw, bh = _xyxy_to_yolo(size, (box["x1"], box["y1"], box["x2"], box["y2"]))
                lines.append(f"{class_map[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            with open(os.path.join(label_folder, Path(item["name"]).stem + ".txt"), "w") as out:
                out.writelines(lines)
            n += 1
    print(f"✅ Đã chuyển {n} ảnh trong {json_folder}")
    return n


def resize_dataset(img_in, label_in, img_out, label_out, size=(640, 640)) -> int:
    """Resize ảnh về `size` và sao chép nhãn.

    Nhãn YOLO đã chuẩn hóa theo kích thước ảnh nên khi resize (kéo giãn) ảnh, toạ độ
    chuẩn hóa KHÔNG đổi — chỉ cần chép nguyên file nhãn. (Notebook resize_and_scale.ipynb
    cũ nhân/chia thêm theo kích thước nên làm sai toạ độ bbox.)
    """
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)
    n = 0
    for fn in os.listdir(img_in):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        with Image.open(os.path.join(img_in, fn)) as img:
            img.resize(size).save(os.path.join(img_out, fn))
        lbl = os.path.join(label_in, Path(fn).stem + ".txt")
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(label_out, Path(fn).stem + ".txt"))
        n += 1
    print(f"✅ Đã resize {n} ảnh -> {img_out}")
    return n


def prepare_from_config(cfg: dict) -> None:
    dcfg = cfg["detection"]["dataset"]
    root = resolve_path(dcfg["root"])
    for split, json_dir in (dcfg.get("json_labels") or {}).items():
        convert_json_to_yolo(resolve_path(json_dir), root / "images" / split, root / "labels" / split)
