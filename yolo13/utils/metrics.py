import torch
import numpy as np

def compute_iou(pred, target, num_classes=19):
    """Intersection over Union for Segmentation."""
    ious = []
    pred = torch.argmax(pred, dim=1) # [B, H, W]
    for cls in range(num_classes):
        pred_inds = pred == cls
        target_inds = target == cls
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union == 0:
            ious.append(float('nan')) # Ignored class
        else:
            ious.append(float(intersection / max(union, 1)))
    return np.nanmean(ious)

def compute_depth_rmse(pred, target):
    """Root Mean Squared Error for Depth."""
    # pred is ordinal bins [B, 100, H, W] -> convert to meters
    pred_depth = torch.argmax(pred, dim=1).float() # Simple decoding
    valid_mask = target > 0
    diff = pred_depth[valid_mask] - target[valid_mask]
    rmse = torch.sqrt(torch.mean(torch.pow(diff, 2)))
    return rmse.item()

def compute_accuracy(pred_box, target_box):
    """Simplified Box Accuracy (IoU-based) for demo."""
    # Real implementation uses pycocotools
    return 0.5 # Placeholder for this demo context
