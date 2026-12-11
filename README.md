# Self-Driving Car Perception

A modular perception pipeline for autonomous driving that combines three tasks on road-scene imagery:

| Task | Model | Dataset | Classes |
|---|---|---|---|
| Semantic segmentation | DeepLabV3 (ResNet-50) | BDD100K | 19 |
| Object detection | YOLOv8m | BDD100K | 10 |
| Lane detection | SCNN (VGG-16) | CULane | 4 lanes |

Each model can be trained, exported and run on its own, or combined into a single inference pipeline for images, videos and webcam streams. Everything is driven by one configuration file and one command-line interface.

## Features

- **One CLI** (`main.py`) for training, export, benchmarking and inference.
- **One YAML config** (`configs/default.yaml`), with command-line overrides.
- **Two-phase training:** the backbone is frozen first, then fine-tuned, for both DeepLabV3 and YOLOv8.
- **Deployment export:** ONNX and TensorRT FP16 for both the segmentation and detection models.
- **Combined visualization:** detection boxes, segmentation masks and lane markings drawn on the same frame, with FPS shown.

## Project Structure

```
self-driving-car-project/
├── main.py                 # Command-line entry point
├── configs/
│   ├── default.yaml        # Main configuration
│   └── bdd100k_yolo.yaml   # YOLO dataset template
├── sdc/                    # Python package
│   ├── segmentation/       # DeepLabV3: dataset, model, loss, metrics, training, export, inference
│   ├── detection/          # YOLOv8: data preparation, training, export, benchmarking, inference
│   ├── lane/               # SCNN wrapper
│   └── fusion/             # Visualization and combined pipeline
├── assets/class_weights/   # Class weights used to handle class imbalance
├── results/                # Reference training logs and benchmark results
├── notebooks/legacy/       # Original exploratory notebooks
├── weights/                # Model checkpoints (not tracked)
├── third_party/            # External dependencies (not tracked)
├── data/                   # Datasets (not tracked)
└── runs/                   # Training and inference outputs (not tracked)
```

## Installation

Requires Python 3.9+ and PyTorch 2.0+. A CUDA-capable GPU is recommended for training; TensorRT is needed only for engine export.

```bash
git clone https://github.com/<username>/self-driving-car-project.git
cd self-driving-car-project
pip install -r requirements.txt
```

To enable lane detection, clone the SCNN PyTorch implementation:

```bash
git clone https://github.com/harryhan618/SCNN_Pytorch.git third_party/SCNN_Pytorch
```

## Data Preparation

Download [BDD100K](https://bdd-data.berkeley.edu/) and arrange it as follows:

```
data/
├── bdd100k_seg/
│   ├── images/{train,val}/*.jpg
│   └── labels/{train,val}/*.png        # label IDs 0–18, 255 = ignore
└── bdd100k_yolo/
    ├── images/{train,val}/*.jpg
    └── labels/{train,val}_json/*.json  # original BDD100K annotations
```

Convert the detection annotations to YOLO format:

```bash
python main.py det-prepare
```

Dataset paths can be changed in `configs/default.yaml`, or set when running a command, for example `--set segmentation.dataset.root=/path/to/bdd100k_seg`.

## Pretrained Weights

Checkpoints are not included in this repository. Place them in `weights/`:

| File | Model | Source |
|---|---|---|
| `yolov8m.pt` | YOLOv8m (COCO) | Downloaded automatically by Ultralytics |
| `deeplabv3_bdd100k_best.pth` | DeepLabV3 | Produced by `seg-train` |
| `scnn_exp10_best.pth` | SCNN (CULane) | `exp10` model from [SCNN_Pytorch](https://github.com/harryhan618/SCNN_Pytorch#trained-model-provided) |

The fine-tuned YOLOv8 weights are written to `runs/detection/yolov8m_finetune/weights/best.pt`. See `weights/README.md` and `third_party/README.md` for details.

## Usage

### Semantic Segmentation

```bash
python main.py seg-train                       # train DeepLabV3
python main.py seg-export --trt                # export to ONNX and TensorRT FP16
```

To resume training:

```bash
python main.py seg-train --set segmentation.training.resume_from=runs/segmentation/last_model.pth
```

### Object Detection

```bash
python main.py det-train --phase all           # phase 1 (frozen backbone) + phase 2 (fine-tuning)
python main.py det-export                      # export to ONNX and TensorRT FP16
python main.py det-benchmark                   # compare PyTorch, ONNX and TensorRT
```

### Combined Inference

```bash
python main.py infer --source data/input/input.mp4                # detection only
python main.py infer --source data/input/input.mp4 --seg --lane   # detection + segmentation + lanes
python main.py infer --source path/to/image.jpg --show            # single image
python main.py infer --source 0                                   # webcam
```

The detector accepts `.pt`, `.onnx` and `.engine` weights:

```bash
python main.py infer --det-weights runs/detection/yolov8m_finetune/weights/best.engine
```

Run `python main.py <command> --help` for all options.

## Configuration

All settings are defined in `configs/default.yaml`, grouped into `segmentation`, `detection`, `lane` and `pipeline` sections. Relative paths are resolved from the project root. Any value can be overridden on the command line:

```bash
python main.py seg-train --set device=cpu segmentation.dataloader.batch_size=4
```

## Results

### Object Detection (YOLOv8m, BDD100K val)

| Format | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Latency (ms/img) |
|---|---|---|---|---|---|
| PyTorch | 0.555 | 0.321 | 0.741 | 0.496 | 7.93 |
| ONNX (GPU) | 0.552 | 0.317 | 0.727 | 0.501 | 12.56 |
| TensorRT FP16 | 0.552 | 0.317 | 0.728 | 0.500 | **2.52** |

TensorRT FP16 is about 3× faster than PyTorch, with a negligible loss in accuracy. Per-class metrics are in `results/detection/`.

### Semantic Segmentation (DeepLabV3, BDD100K val)

After 100 epochs: **mIoU 0.300**, **pixel accuracy 0.883**. The full training log is in `results/segmentation/deeplab_train_log.txt`.

## Acknowledgements

This project builds on the following works:

- **SCNN** — X. Pan, J. Shi, P. Luo, X. Wang, X. Tang. *Spatial As Deep: Spatial CNN for Traffic Scene Understanding.* AAAI 2018.
  [[arXiv]](https://arxiv.org/abs/1712.06080) [[Official code]](https://github.com/XingangPan/SCNN) [[PyTorch implementation]](https://github.com/harryhan618/SCNN_Pytorch)
- **DeepLabV3** — L.-C. Chen, G. Papandreou, F. Schroff, H. Adam. *Rethinking Atrous Convolution for Semantic Image Segmentation.* arXiv 2017.
  [[arXiv]](https://arxiv.org/abs/1706.05587) [[torchvision]](https://pytorch.org/vision/stable/models/deeplabv3.html)
- **YOLOv8** — G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8.* 2023.
  [[Code]](https://github.com/ultralytics/ultralytics)
- **BDD100K** — F. Yu, H. Chen, X. Wang, W. Xian, Y. Chen, F. Liu, V. Madhavan, T. Darrell. *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020.
  [[arXiv]](https://arxiv.org/abs/1805.04687) [[Dataset]](https://bdd-data.berkeley.edu/)
