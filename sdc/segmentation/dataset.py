"""Dataset BDD100K (ảnh .jpg + mask .png) và các phép biến đổi Albumentations."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BDD100KSegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_paths = sorted(os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(".jpg"))
        self.mask_paths = sorted(os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith(".png"))
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError(f"Số ảnh ({len(self.image_paths)}) khác số mask ({len(self.mask_paths)}) "
                             f"trong {image_dir} / {mask_dir}")
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask = np.array(Image.open(self.mask_paths[idx]))
        if self.transform:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        return image, mask.long()


def build_transforms(image_size):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    h, w = image_size
    train = A.Compose([
        A.Resize(height=h, width=w),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    val = A.Compose([
        A.Resize(height=h, width=w),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return train, val
