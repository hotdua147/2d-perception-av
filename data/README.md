# data

Cấu trúc mong đợi (có thể đổi trong `configs/default.yaml`):

```
data/
├── bdd100k_seg/            # phân đoạn (DeepLabV3)
│   ├── images/{train,val}/*.jpg
│   └── labels/{train,val}/*.png      # mask nhãn 0..18, 255 = bỏ qua
├── bdd100k_yolo/           # phát hiện (YOLOv8)
│   ├── images/{train,val}/*.jpg
│   └── labels/
│       ├── {train,val}/*.txt         # sinh bởi: python main.py det-prepare
│       └── {train,val}_json/*.json   # nhãn gốc BDD100K
└── input/input.mp4         # video thử pipeline
```

Nếu dữ liệu nằm chỗ khác, chỉ cần trỏ đường dẫn tuyệt đối, vd.
`python main.py seg-train --set segmentation.dataset.root=/mnt/bdd100k`
