import torch
import torch.nn as nn
import math
from yolo13.models.common import Conv, Concat

class DetectHead(nn.Module):
    """YOLOv8 Decoupled Detection Head."""
    def __init__(self, ch, nc=80): 
        # ch is a list of channel counts from P3, P4, P5
        super().__init__()
        self.nc = nc # number of classes
        self.nl = len(ch) # number of detection layers
        self.reg_max = 16 # DFL channels (default)
        self.no = nc + self.reg_max * 4 # number of outputs per anchor
        
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        # x is a list of 3 tensors [P3, P4, P5]
        for i in range(self.nl):
            # Concatenate box and class predictions
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        return x # Returns list of raw outputs [B, no, H, W] for loss computation

class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL)."""
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)

class SegmentHead(nn.Module):
    """Semantic Segmentation Head."""
    def __init__(self, ch, nc=19):
        # ch is list [P3, P5] (High res, Low res)
        super().__init__()
        self.nc = nc
        c_hidden = 128
        
        # Adapters for inputs
        self.up_p5 = nn.Sequential(
            Conv(ch[1], c_hidden, 1),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        )
        self.conv_p3 = Conv(ch[0], c_hidden, 1)
        
        # Fusion
        self.fuse = nn.Sequential(
            Conv(c_hidden * 2, c_hidden, 3),
            nn.Conv2d(c_hidden, nc, 1)
        )

    def forward(self, x):
        # x is [P3, P5]
        p3, p5 = x[0], x[1]
        p5_up = self.up_p5(p5)
        
        # Check size alignment (sometimes off by 1 pixel)
        if p5_up.shape[-2:] != p3.shape[-2:]:
            p5_up = torch.nn.functional.interpolate(p5_up, size=p3.shape[-2:], mode='bilinear', align_corners=False)
            
        fused = torch.cat([self.conv_p3(p3), p5_up], dim=1)
        return self.fuse(fused)

class DepthHead(nn.Module):
    """Monocular Depth Estimation Head (Ordinal)."""
    def __init__(self, ch, bins=100):
        super().__init__()
        self.bins = bins
        # We process P3, P4, P5, Fuse them
        self.adapters = nn.ModuleList([Conv(c, 64, 1) for c in ch])
        
        self.fusion = Conv(64 * 3, 128, 3)
        self.output = nn.Conv2d(128, bins, 1)

    def forward(self, x):
        # Upsample all to P3 size
        target_size = x[0].shape[-2:]
        feats = []
        for i, feat in enumerate(x):
            adapted = self.adapters[i](feat)
            if adapted.shape[-2:] != target_size:
                adapted = torch.nn.functional.interpolate(adapted, size=target_size, mode='bilinear', align_corners=False)
            feats.append(adapted)
            
        fused = self.fusion(torch.cat(feats, 1))
        return self.output(fused)

class SLAMHead(nn.Module):
    """Visual SLAM Head (Keypoints + Descriptors)."""
    def __init__(self, ch, desc_dim=256):
        super().__init__()
        # Input is usually P3 (high res)
        c1 = ch[0] if isinstance(ch, list) else ch
        
        # Detector Branch (Heatmap)
        self.det = nn.Sequential(
            Conv(c1, 128, 3),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )
        
        # Descriptor Branch (Features)
        self.desc = nn.Sequential(
            Conv(c1, 256, 3),
            nn.Conv2d(256, desc_dim, 1)
        )

    def forward(self, x):
        # Handle list input
        feat = x[0] if isinstance(x, list) else x
        return self.det(feat), self.desc(feat)

class TrackHead(nn.Module):
    """Object Tracking Embedding Head (ReID)."""
    def __init__(self, ch, emb_dim=512):
        super().__init__()
        # Input is usually P4+P5
        c_in = sum(ch) if isinstance(ch, list) else ch
        
        self.conv = nn.Sequential(
            Conv(c_in, 256, 3),
            nn.AdaptiveAvgPool2d(1), # Global pool
            nn.Flatten()
        )
        self.fc = nn.Linear(256, emb_dim)
        
    def forward(self, x):
        # Concatenate features if list
        if isinstance(x, list):
            # Scale align
            target = x[0].shape[-2:]
            feats = []
            for feat in x:
                if feat.shape[-2:] != target:
                    feats.append(torch.nn.functional.interpolate(feat, size=target, mode='nearest'))
                else:
                    feats.append(feat)
            x = torch.cat(feats, 1)
            
        embed = self.conv(x)
        embed = self.fc(embed)
        # Normalize for cosine similarity
        return torch.nn.functional.normalize(embed, p=2, dim=1)
