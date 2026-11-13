#!/usr/bin/env python3
"""CLI chung cho toàn bộ dự án Self-Driving Car Perception.

Ví dụ:
  python main.py seg-train
  python main.py seg-export --trt
  python main.py det-prepare
  python main.py det-train --phase all
  python main.py det-export
  python main.py det-benchmark
  python main.py infer --source data/input/input.mp4 --seg --lane
  python main.py infer --source 0                   # webcam
  python main.py seg-train --set segmentation.training.epochs=50 device=cpu
"""
from __future__ import annotations

import argparse

from sdc.config import load_config, resolve_path


def _cmd_seg_train(cfg, args):
    from sdc.segmentation.train import train
    train(cfg)


def _cmd_seg_export(cfg, args):
    from sdc.segmentation.export import build_engine, export_onnx
    if not args.skip_onnx:
        export_onnx(cfg)
    if args.trt:
        build_engine(cfg)


def _cmd_det_prepare(cfg, args):
    from sdc.detection.data import prepare_from_config, resize_dataset
    if args.resize:
        src_img, src_lbl, dst_img, dst_lbl = map(resolve_path, args.resize)
        resize_dataset(src_img, src_lbl, dst_img, dst_lbl, (args.size, args.size))
    else:
        prepare_from_config(cfg)


def _cmd_det_train(cfg, args):
    from sdc.detection.train import train
    train(cfg, phase=args.phase, resume=args.resume)


def _cmd_det_export(cfg, args):
    from sdc.detection.export import export
    export(cfg, weights=args.weights, formats=args.formats, half=not args.fp32)


def _cmd_det_benchmark(cfg, args):
    from sdc.detection.benchmark import run
    run(cfg, plot=not args.no_plot)


def _cmd_infer(cfg, args):
    from sdc.fusion.pipeline import PerceptionPipeline
    p = cfg["pipeline"]
    if args.no_det:
        p["use_detection"] = False
    if args.seg:
        p["use_segmentation"] = True
    if args.lane:
        p["use_lane"] = True
    if args.det_weights:
        cfg["detection"]["inference"]["weights"] = args.det_weights
    if args.seg_weights:
        cfg["segmentation"]["inference"]["weights"] = args.seg_weights
    source = args.source or p["input"]
    source = source if str(source).isdigit() else resolve_path(source)
    output = resolve_path(args.output or (None if str(source).isdigit() else p["output"]))
    PerceptionPipeline(cfg).run(source, output, show=args.show)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="file YAML (mặc định configs/default.yaml)")
    common.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="ghi đè config, vd. segmentation.training.epochs=50")

    parser = argparse.ArgumentParser(description="Self-Driving Car Perception (DeepLabV3 + YOLOv8 + SCNN)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("seg-train", parents=[common], help="Huấn luyện DeepLabV3")
    s.set_defaults(func=_cmd_seg_train)

    s = sub.add_parser("seg-export", parents=[common], help="Xuất DeepLabV3 -> ONNX (+ TensorRT)")
    s.add_argument("--trt", action="store_true", help="build thêm TensorRT engine")
    s.add_argument("--skip-onnx", action="store_true", help="chỉ build engine từ ONNX có sẵn")
    s.set_defaults(func=_cmd_seg_export)

    s = sub.add_parser("det-prepare", parents=[common], help="Chuyển nhãn BDD100K JSON -> YOLO / resize ảnh")
    s.add_argument("--resize", nargs=4, metavar=("IMG_IN", "LBL_IN", "IMG_OUT", "LBL_OUT"))
    s.add_argument("--size", type=int, default=640)
    s.set_defaults(func=_cmd_det_prepare)

    s = sub.add_parser("det-train", parents=[common], help="Huấn luyện YOLOv8m (2 giai đoạn)")
    s.add_argument("--phase", choices=["phase1", "phase2", "all"], default="all")
    s.add_argument("--resume", action="store_true", help="tiếp tục từ last.pt của giai đoạn tương ứng")
    s.set_defaults(func=_cmd_det_train)

    s = sub.add_parser("det-export", parents=[common], help="Xuất YOLOv8 -> ONNX / TensorRT")
    s.add_argument("--weights", default=None)
    s.add_argument("--formats", nargs="+", default=["onnx", "engine"])
    s.add_argument("--fp32", action="store_true", help="tắt FP16")
    s.set_defaults(func=_cmd_det_export)

    s = sub.add_parser("det-benchmark", parents=[common], help="So sánh .pt / ONNX / TensorRT")
    s.add_argument("--no-plot", action="store_true")
    s.set_defaults(func=_cmd_det_benchmark)

    s = sub.add_parser("infer", parents=[common], help="Chạy pipeline kết hợp trên ảnh/video/webcam")
    s.add_argument("--source", default=None, help="ảnh, video hoặc chỉ số webcam (0)")
    s.add_argument("--output", default=None)
    s.add_argument("--seg", action="store_true", help="bật phân đoạn DeepLabV3")
    s.add_argument("--lane", action="store_true", help="bật làn đường SCNN")
    s.add_argument("--no-det", action="store_true", help="tắt YOLO")
    s.add_argument("--det-weights", default=None)
    s.add_argument("--seg-weights", default=None)
    s.add_argument("--show", action="store_true", help="hiển thị cửa sổ OpenCV")
    s.set_defaults(func=_cmd_infer)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.func(cfg, args)


if __name__ == "__main__":
    main()
