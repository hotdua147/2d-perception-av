import torch


def compute_metrics(logits, masks, num_classes: int, ignore_index: int = 255):
    """Trả về (IoU theo lớp [np.ndarray], pixel accuracy)."""
    preds = logits.argmax(dim=1).view(-1)
    masks = masks.view(-1)
    valid = masks != ignore_index
    preds, masks = preds[valid], masks[valid]

    inter = torch.zeros(num_classes, device=preds.device)
    union = torch.zeros(num_classes, device=preds.device)
    for c in range(num_classes):
        p, t = preds == c, masks == c
        inter[c] = (p & t).sum()
        union[c] = (p | t).sum()

    iou = torch.nan_to_num(inter / (union + 1e-6), nan=0.0)
    acc = (preds == masks).sum().float() / max(masks.numel(), 1)
    return iou.cpu().numpy(), acc.item()


@torch.no_grad()
def validate(model, loader, device, num_classes, ignore_index=255, class_names=None):
    model.eval()
    total_iou = torch.zeros(num_classes)
    total_acc, n = 0.0, 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        iou, acc = compute_metrics(model(images)["out"], masks, num_classes, ignore_index)
        total_iou += torch.from_numpy(iou)
        total_acc += acc
        n += 1
    mean_iou = (total_iou / max(n, 1)).numpy()
    print("\n📊 IoU theo từng lớp:")
    for i, v in enumerate(mean_iou):
        name = class_names[i] if class_names else f"Class {i:02d}"
        print(f"  {name:<14}: IoU = {v:.4f}")
    return float(mean_iou.mean()), total_acc / max(n, 1)
