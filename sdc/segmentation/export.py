"""Xuất DeepLabV3 sang ONNX và build TensorRT engine (chuyển từ convert.ipynb)."""
from __future__ import annotations

from pathlib import Path

from ..config import resolve_path


def export_onnx(cfg: dict) -> Path:
    import torch

    from .model import build_deeplabv3, load_checkpoint

    seg = cfg["segmentation"]
    ecfg = seg["export"]
    h, w = ecfg["input_size"]
    model = build_deeplabv3(seg["dataset"]["num_classes"], pretrained_backbone=False, use_aux=False)
    load_checkpoint(model, resolve_path(ecfg["checkpoint"]))
    model.eval()

    class _OutOnly(torch.nn.Module):  # ONNX chỉ cần tensor "out"
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["out"]

    onnx_path = resolve_path(ecfg["onnx_path"])
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _OutOnly(model), torch.randn(1, 3, h, w), str(onnx_path),
        input_names=["input"], output_names=["output"], opset_version=ecfg.get("opset", 11),
        do_constant_folding=True,
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    try:
        import onnx

        onnx.checker.check_model(onnx.load(str(onnx_path)))
        print("✅ ONNX model hợp lệ")
    except ImportError:
        pass
    print(f"✅ Đã xuất ONNX: {onnx_path}")
    return onnx_path


def build_engine(cfg: dict) -> Path:
    import tensorrt as trt

    ecfg = cfg["segmentation"]["export"]
    onnx_path, engine_path = resolve_path(ecfg["onnx_path"]), resolve_path(ecfg["engine_path"])
    h, w = ecfg["input_size"]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("❌ Không parse được ONNX!")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if ecfg.get("fp16", True):
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(network.get_input(0).name, (1, 3, h, w), (1, 3, h, w), (ecfg.get("max_batch", 4), 3, h, w))
    config.add_optimization_profile(profile)

    print("⚙️ Đang build TensorRT engine...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("❌ Lỗi khi build TensorRT engine!")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(serialized)
    print(f"✅ Engine đã lưu tại: {engine_path}")
    return engine_path
