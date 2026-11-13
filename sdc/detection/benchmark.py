"""So sánh PyTorch / ONNX / TensorRT trên tập val (chuyển từ benchmark.ipynb)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import resolve_path
from .data import build_data_yaml


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def run(cfg: dict, plot: bool = True) -> pd.DataFrame:
    from ultralytics import YOLO

    det = cfg["detection"]
    bcfg = det["benchmark"]
    data_yaml = str(build_data_yaml(cfg))
    out_dir = resolve_path(bcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = resolve_path(cfg.get("runs_dir", "runs")) / "val"

    rows = []
    for name, path in (bcfg.get("models") or {}).items():
        path = resolve_path(path)
        row = {"Model Type": name, "mAP@0.5": np.nan, "mAP@0.5:0.95": np.nan, "Precision": np.nan,
               "Recall": np.nan, "Inference Speed (ms/image)": np.nan}
        if path is None or not path.exists():
            print(f"⏭️ Bỏ qua {name}: không thấy {path}")
            rows.append({**row, "Status": "NOT FOUND"})
            continue
        print(f"\n{'=' * 50}\n🚀 Benchmark: {name}\n{'=' * 50}")
        try:
            m = YOLO(str(path)).val(data=data_yaml, imgsz=det["imgsz"], batch=bcfg["batch"],
                                    device=cfg.get("device", "cuda"), split="val", save_json=True,
                                    name=_slug(name), project=str(runs), exist_ok=True)
            rows.append({**row, "mAP@0.5": m.box.map50, "mAP@0.5:0.95": m.box.map, "Precision": m.box.mp,
                         "Recall": m.box.mr, "Inference Speed (ms/image)": m.speed["inference"],
                         "Status": "SUCCESS"})
            pd.DataFrame({"Class": list(m.names.values()), "mAP@0.5": m.box.ap50, "Precision": m.box.p,
                          "Recall": m.box.r, "F1-score": m.box.f1}) \
                .to_csv(out_dir / f"class_metrics_{_slug(name)}.csv", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"❌ Lỗi khi benchmark {name}: {e}")
            rows.append({**row, "Status": "FAILED TO RUN"})

    df = pd.DataFrame(rows).round(4)
    print("\n" + df.to_string(index=False))
    df.to_csv(out_dir / "models_comparison_summary.csv", index=False)

    if plot and (df["Status"] == "SUCCESS").any():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ok = df[df["Status"] == "SUCCESS"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].bar(ok["Model Type"], ok["Inference Speed (ms/image)"], color="#4C78A8")
        axes[0].set_title("Tốc độ inference (ms/ảnh)")
        axes[1].bar(ok["Model Type"], ok["mAP@0.5"], color="#72B7B2")
        axes[1].set_title("mAP@0.5")
        axes[1].set_ylim(0, 1)
        for ax in axes:
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "models_comparison.png", dpi=120)
        print(f"📈 Biểu đồ: {out_dir / 'models_comparison.png'}")
    return df
