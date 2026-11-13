"""Pipeline kết hợp YOLOv8 + DeepLabV3 + SCNN trên ảnh / video / webcam
(thay cho run_combined_inference.ipynb và test_image_video_webcam.ipynb)."""
from __future__ import annotations

from pathlib import Path

import cv2

from ..config import resolve_path, resolve_weights
from ..utils import FPSMeter, draw_fps, open_video
from .visualize import visualize_all

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


class PerceptionPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        pcfg = cfg["pipeline"]
        device = cfg.get("device", "cuda")
        self.seg_alpha = pcfg.get("seg_alpha", 0.4)
        self.show_fps = pcfg.get("show_fps", True)
        self.detector = self.segmenter = self.lane = None

        if pcfg.get("use_detection", True):
            from ..detection.predictor import DetectionPredictor

            d = cfg["detection"]
            print("🔹 Loading YOLOv8...")
            self.detector = DetectionPredictor(resolve_weights(d["inference"]["weights"]), d["imgsz"],
                                               d["inference"].get("conf", 0.25), device)
        if pcfg.get("use_segmentation", False):
            from ..segmentation.predictor import SegmentationPredictor

            s = cfg["segmentation"]
            print("🔹 Loading DeepLabV3...")
            self.segmenter = SegmentationPredictor(resolve_path(s["inference"]["weights"]),
                                                   s["dataset"]["num_classes"], s["inference"]["input_size"], device)
        if pcfg.get("use_lane", False):
            from ..lane.scnn import SCNNLaneDetector

            l = cfg["lane"]
            print("🔹 Loading SCNN...")
            self.lane = SCNNLaneDetector(resolve_path(l["scnn_repo"]), resolve_path(l["checkpoint"]),
                                         l["input_size"], l["mean"], l["std"], device,
                                         l.get("use_exist", True))
        if not any((self.detector, self.segmenter, self.lane)):
            raise ValueError("Pipeline không có mô hình nào được bật (pipeline.use_*).")

    def process(self, frame_bgr):
        dets = self.detector.predict(frame_bgr) if self.detector else None
        seg = self.segmenter.predict(frame_bgr) if self.segmenter else None
        lane = self.lane.predict(frame_bgr)[0] if self.lane else None
        return visualize_all(frame_bgr, dets, lane_mask=lane, seg_mask=seg, seg_alpha=self.seg_alpha)

    def run_image(self, path, output=None, show=False):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {path}")
        meter = FPSMeter()
        meter.start()
        out = self.process(img)
        fps = meter.stop()
        if self.show_fps:
            draw_fps(out, fps)
        output = Path(output) if output else Path(path).with_name(Path(path).stem + "_out.jpg")
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), out)
        print(f"📸 Đã lưu: {output} ({1000 / fps if fps else 0:.1f} ms)")
        if show:
            cv2.imshow("Perception", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return out

    def run_video(self, source, output=None, show=False):
        try:
            from tqdm import tqdm
        except ImportError:  # tqdm là tùy chọn
            def tqdm(x, **_):
                return x

        cap, writer, (_, _, _, total) = open_video(source, output)
        meter = FPSMeter()
        frames = range(total) if total > 0 else iter(int, 1)
        try:
            for _ in tqdm(frames, desc="Processing"):
                ok, frame = cap.read()
                if not ok:
                    break
                meter.start()
                out = self.process(frame)
                fps = meter.stop()
                if self.show_fps:
                    draw_fps(out, fps)
                if writer:
                    writer.write(out)
                if show:
                    cv2.imshow("Perception", out)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        print("🛑 Dừng theo yêu cầu")
                        break
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        print(f"\n✅ Đã xử lý {len(meter.times)} frame | FPS trung bình: {meter.average:.2f}")
        if output:
            print(f"📤 Output: {output}")

    def run(self, source, output=None, show=False):
        if str(source).isdigit():
            return self.run_video(source, output, show=True)
        if Path(source).suffix.lower() in IMAGE_EXT:
            return self.run_image(source, output, show)
        return self.run_video(source, output, show)
