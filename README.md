# Self-Driving Car Perception

Dự án hợp nhất từ hai dự án con:

| Dự án cũ | Nội dung | Nay nằm ở |
|---|---|---|
| `deeplabv3_plus/` | Phân đoạn ngữ nghĩa BDD100K (DeepLabV3-ResNet50, 19 lớp) | `sdc/segmentation/` |
| `ComputerVision/yolov8m/` | Phát hiện vật thể BDD100K (YOLOv8m, 10 lớp) | `sdc/detection/` |
| `ComputerVision/fusion.py` + `run_combined_inference.ipynb` | Ghép YOLO + làn đường SCNN | `sdc/fusion/`, `sdc/lane/` |

Mọi thứ dùng **một file cấu hình** (`configs/default.yaml`), **một CLI** (`main.py`) và
**đường dẫn tương đối** theo thư mục dự án — không còn hard-code `/home/hotdua147/...`.

## Cấu trúc

```
self-driving-car-project/
├── main.py                     # CLI: seg-train, seg-export, det-*, infer
├── configs/
│   ├── default.yaml            # cấu hình chung (seg + det + lane + pipeline)
│   └── bdd100k_yolo.yaml       # template dataset cho Ultralytics
├── sdc/                        # package Python
│   ├── config.py, utils.py
│   ├── segmentation/           # dataset, model, losses, metrics, train, export, predictor, palette
│   ├── detection/              # data (JSON→YOLO, resize), train, export, benchmark, predictor
│   ├── lane/scnn.py            # wrapper SCNN (bản PyTorch, clone vào third_party/)
│   └── fusion/                 # visualize (từ fusion.py) + pipeline kết hợp
├── assets/class_weights/       # trọng số lớp cho DeepLab và YOLO
├── weights/                    # chỗ đặt checkpoint (không đưa lên git)
├── results/                    # log train DeepLab, CSV benchmark YOLO (kết quả cũ)
├── notebooks/legacy/           # notebook gốc, giữ nguyên để tham khảo
├── third_party/                # chỗ clone SCNN_Pytorch (không đưa lên git)
├── data/                       # dữ liệu (xem data/README.md)
└── runs/                       # checkpoint, log, export sinh ra khi chạy
```

## Cài đặt

```bash
pip install -r requirements.txt

# (tùy chọn) phát hiện làn đường SCNN
git clone https://github.com/harryhan618/SCNN_Pytorch.git third_party/SCNN_Pytorch
```

## Sử dụng

```bash
# --- Phân đoạn (DeepLabV3) ---
python main.py seg-train
python main.py seg-train --set segmentation.training.resume_from=runs/segmentation/last_model.pth
python main.py seg-export --trt            # ONNX + TensorRT FP16

# --- Phát hiện (YOLOv8m) ---
python main.py det-prepare                 # nhãn BDD100K JSON -> YOLO txt
python main.py det-train --phase all       # phase1 (freeze 10 layer) rồi phase2 (fine-tune)
python main.py det-export                  # best.pt -> ONNX + TensorRT FP16
python main.py det-benchmark               # so sánh .pt / ONNX / TensorRT -> results/detection

# --- Pipeline kết hợp ---
python main.py infer --source data/input/input.mp4                 # chỉ YOLO
python main.py infer --source data/input/input.mp4 --seg           # YOLO + DeepLab
python main.py infer --source data/input/input.mp4 --seg --lane    # + SCNN
python main.py infer --source path/to/image.jpg --show
python main.py infer --source 0                                    # webcam
python main.py infer --det-weights runs/detection/yolov8m_finetune/weights/best.engine
```

Ghi đè bất kỳ giá trị nào trong config bằng `--set key.sub=value`, ví dụ
`--set device=cpu segmentation.dataloader.batch_size=4`.

### Trọng số (không có trong repo)

Repo không chứa checkpoint; thư mục `weights/` đã được `.gitignore`. Xem `weights/README.md`.

- `yolov8m.pt` gốc: Ultralytics **tự tải** khi chạy lần đầu.
- `weights/deeplabv3_bdd100k_best.pth`: checkpoint DeepLab của bạn (vd. `best_model_73.pth`).
- `weights/scnn_exp10_best.pth`: model CULane `exp10_best.pth` có sẵn của repo SCNN_Pytorch (nếu dùng `--lane`, xem `third_party/README.md`).
- YOLO đã fine-tune: sinh ra ở `runs/detection/yolov8m_finetune/weights/best.pt` sau khi train,
  hoặc chép vào `weights/` rồi dùng `--det-weights weights/best.pt`.

## Kết quả cũ

- **YOLOv8m** (`results/detection/yolov8m_models_comparison_summary.csv`):

  | Định dạng | mAP@0.5 | mAP@0.5:0.95 | ms/ảnh |
  |---|---|---|---|
  | PyTorch (.pt) | 0.5545 | 0.3214 | 7.93 |
  | ONNX (GPU) | 0.5523 | 0.3172 | 12.56 |
  | TensorRT FP16 | 0.5523 | 0.3171 | 2.52 |

- **DeepLabV3**: `results/segmentation/deeplab_train_log.txt` (epoch 100: mIoU ≈ 0.30, pixel acc ≈ 0.88).

## Những thay đổi so với mã cũ

- Gộp `config.yaml` (DeepLab) và `bdd100k.yaml` (YOLO) vào một config; data yaml của YOLO
  được sinh tự động với đường dẫn tuyệt đối từ config.
- `models/model.py` và hàm model trong `train.ipynb` lệch nhau → thống nhất theo cách của
  `train.ipynb` (thay `classifier[4]`), nên checkpoint đã train vẫn nạp được.
- Khi unfreeze backbone, scheduler được tạo lại theo optimizer mới (code cũ giữ scheduler
  gắn với optimizer cũ nên LR không còn được điều chỉnh).
- Pipeline dùng `YOLO()` của Ultralytics cho cả `.pt/.onnx/.engine` → có bbox với TensorRT
  (các cell ONNXRuntime/PyCUDA cũ chưa giải mã đầu ra nên không vẽ được box).
- YOLO nhận ảnh **BGR** (code cũ đưa RGB vào Ultralytics làm đảo kênh màu).
- SCNN `exp10_best.pth` giờ được chuẩn hóa bằng ImageNet mean/std như `test_CULane.py` của repo
  (notebook cũ dùng mean/std CULane, vốn chỉ dành cho model `vgg_SCNN_DULR_w9`).
- `visualize_all` chịu được `yolo_results=None` (code cũ bị lỗi khi chạy cell ONNX).
- Bảng màu phân đoạn cố định theo 19 lớp BDD100K thay vì random; tiền xử lý DeepLab luôn
  có chuẩn hóa ImageNet (cell TensorRT cũ thiếu bước này).
- `resize_and_scale.ipynb` cũ tính lại toạ độ bbox sai (nhãn YOLO đã chuẩn hóa nên không
  đổi khi resize) → `det-prepare --resize` chỉ chép nguyên nhãn.
- Checkpoint DeepLab lưu `last_model.pth` + `best_model.pth` thay vì một file mỗi epoch.

## Ghi công

- **SCNN**: Xingang Pan, Jianping Shi, Ping Luo, Xiaogang Wang, Xiaoou Tang.
  *Spatial As Deep: Spatial CNN for Traffic Scene Understanding*, AAAI 2018 —
  [XingangPan/SCNN](https://github.com/XingangPan/SCNN). Bản PyTorch dùng trong dự án:
  [harryhan618/SCNN_Pytorch](https://github.com/harryhan618/SCNN_Pytorch).
- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics).
- **DeepLabV3**: [torchvision](https://pytorch.org/vision/stable/models/deeplabv3.html).
- **Dữ liệu**: [BDD100K](https://bdd-data.berkeley.edu/).
