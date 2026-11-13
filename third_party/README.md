# third_party

Thư mục cho mã nguồn bên ngoài (không đưa lên git, xem `.gitignore`).

## SCNN (phát hiện làn đường)

- **Mô hình gốc:** SCNN — Xingang Pan et al., *"Spatial As Deep: Spatial CNN for Traffic Scene
  Understanding"*, AAAI 2018 — https://github.com/XingangPan/SCNN
  (bản chính thức viết bằng **Lua Torch7**, không import được từ Python).
- **Bản dùng trong dự án:** https://github.com/harryhan618/SCNN_Pytorch — bản viết lại bằng
  **PyTorch** dựa trên repo gốc. Đây là package `SCNN_Pytorch` mà `sdc/lane/scnn.py` import
  (`SCNN_Pytorch.model.SCNN`, `SCNN_Pytorch.utils.transforms`), và checkpoint `exp10`
  (CULane) cũng theo cấu trúc của repo này.

Phần wrapper `sdc/lane/scnn.py` làm giống `test_CULane.py` / `demo_test.py` của repo:
`SCNN(input_size=(800, 288), pretrained=False)`, nạp `save_dict['net']`, tiền xử lý
`Resize -> ToTensor (/255) -> Normalize`, lấy `seg_pred, exist_pred = net(x)[:2]`.

### Trọng số có sẵn của repo

| Checkpoint | Mô tả | Chuẩn hóa (`lane.mean` / `lane.std`) |
|---|---|---|
| `exp10_best.pth` (**mặc định**) | Model CULane tác giả repo train, cấu hình `experiments/exp10` | ImageNet `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| `vgg_SCNN_DULR_w9.pth` | Model chuyển từ bản Lua gốc của XingangPan | CULane `[0.3598, 0.3653, 0.3662]` / `[0.2573, 0.2663, 0.2756]` |

Link tải (Google Drive) nằm trong mục *Trained Model Provided* của
[README repo](https://github.com/harryhan618/SCNN_Pytorch#trained-model-provided).
Tải `exp10_best.pth` về rồi đặt thành `weights/scnn_exp10_best.pth`.

> Notebook cũ dùng mean/std của CULane cho `exp10_best.pth`, tức là chuẩn hóa sai so với lúc
> train; config mới đã sửa thành ImageNet.

### Cài đặt

Từ thư mục gốc dự án:

```bash
git clone https://github.com/harryhan618/SCNN_Pytorch.git third_party/SCNN_Pytorch
```

Kết quả cần có: `third_party/SCNN_Pytorch/model.py` và `third_party/SCNN_Pytorch/utils/transforms/`.

Sau đó:

1. Tải `exp10_best.pth` (xem bảng trên) về `weights/scnn_exp10_best.pth`
   (hoặc sửa `lane.checkpoint` trong `configs/default.yaml`).
2. Chạy: `python main.py infer --source data/input/input.mp4 --lane`

> Muốn dùng git submodule thay cho clone thủ công:
> xóa dòng `third_party/SCNN_Pytorch/` trong `.gitignore`, rồi
> `git submodule add https://github.com/harryhan618/SCNN_Pytorch.git third_party/SCNN_Pytorch`.
> Người khác clone dự án dùng `git clone --recurse-submodules ...`.
