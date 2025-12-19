import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.device = next(model.parameters()).device
        self.nc = model.yaml['nc']
        
        # --- Task Specific Loss Functions ---
        self.bce = nn.BCEWithLogitsLoss(reduction='mean') # Changed to mean
        self.seg_loss = nn.CrossEntropyLoss(ignore_index=255, reduction='mean') 
        self.depth_loss = nn.CrossEntropyLoss(reduction='mean')
        self.mse = nn.MSELoss(reduction='mean')
        self.triplet_loss = nn.TripletMarginLoss(margin=1.0, reduction='mean')

        # --- Uncertainty Weights (Learnable) ---
        self.log_vars = nn.Parameter(torch.zeros(5, requires_grad=True, device=self.device))

    def compute_loss(self, preds, targets):
        
        # 1. Detection Loss
        # Ensure it's a scalar mean
        l_det = torch.tensor(0.0, device=self.device, requires_grad=True)
        if 'box_loss' in targets:
             l_det = targets['box_loss'].mean() 
        
        # 2. Segmentation Loss
        l_seg = torch.tensor(0.0, device=self.device, requires_grad=True)
        if 'seg' in targets and 'segment' in preds:
            pred_seg = preds['segment']
            gt_seg = targets['seg']
            if pred_seg.shape[-2:] != gt_seg.shape[-2:]:
                pred_seg = F.interpolate(pred_seg, size=gt_seg.shape[-2:], mode='bilinear', align_corners=False)
            l_seg = self.seg_loss(pred_seg, gt_seg.long())

        # 3. Depth Loss
        l_depth = torch.tensor(0.0, device=self.device, requires_grad=True)
        if 'depth' in targets and 'depth' in preds:
            pred_depth = preds['depth']
            gt_depth = targets['depth']
            if pred_depth.shape[-2:] != gt_depth.shape[-2:]:
                pred_depth = F.interpolate(pred_depth, size=gt_depth.shape[-2:], mode='bilinear', align_corners=False)
            l_depth = self.depth_loss(pred_depth, gt_depth.long())

        # 4. SLAM Loss
        l_slam = torch.tensor(0.0, device=self.device, requires_grad=True)
        if 'slam_map' in targets and 'slam_score' in preds:
            pred_map = preds['slam_score']
            gt_map = targets['slam_map']
            if pred_map.shape[-2:] != gt_map.shape[-2:]:
                pred_map = F.interpolate(pred_map, size=gt_map.shape[-2:], mode='bilinear', align_corners=False)
            l_slam = self.mse(pred_map, gt_map)

        # 5. Tracking Loss
        l_track = torch.tensor(0.0, device=self.device, requires_grad=True)

        # --- Uncertainty Weighting ---
        # Note: We clone log_vars to avoid in-place op errors
        log_vars = self.log_vars
        
        loss_det   = (l_det   * torch.exp(-log_vars[0])) + (log_vars[0] / 2)
        loss_seg   = (l_seg   * torch.exp(-log_vars[1])) + (log_vars[1] / 2)
        loss_depth = (l_depth * torch.exp(-log_vars[2])) + (log_vars[2] / 2)
        loss_slam  = (l_slam  * torch.exp(-log_vars[3])) + (log_vars[3] / 2)
        loss_track = (l_track * torch.exp(-log_vars[4])) + (log_vars[4] / 2)
        
        total_loss = loss_det + loss_seg + loss_depth + loss_slam + loss_track
        
        # Final safety check: Mean
        return total_loss.mean(), [l_det, l_seg, l_depth, l_slam, l_track]
