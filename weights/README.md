# weights

Thư mục chứa checkpoint — **không đưa lên git** (xem `.gitignore`).

| File | Dùng cho | Nguồn |
|---|---|---|
| `yolov8m.pt` | YOLO gốc để fine-tune | Ultralytics tự tải, không cần đặt vào đây |
| `best.pt` / `best.onnx` / `best.engine` | YOLO đã fine-tune | `python main.py det-train` / `det-export` |
| `deeplabv3_bdd100k_best.pth` | DeepLabV3 | `python main.py seg-train` (copy từ `runs/segmentation/best_model.pth`) |
| `deeplabv3_bdd100k.onnx`, `*_fp16.engine` | DeepLabV3 tối ưu | `python main.py seg-export --trt` |
| `scnn_exp10_best.pth` | SCNN (làn đường) | `exp10_best.pth` có sẵn của [harryhan618/SCNN_Pytorch](https://github.com/harryhan618/SCNN_Pytorch#trained-model-provided) (xem `third_party/README.md`) |

Có thể chia sẻ checkpoint qua GitHub Releases, Google Drive hoặc Hugging Face Hub.
