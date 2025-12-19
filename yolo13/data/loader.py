import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class UnifiedDataset(Dataset):
    def __init__(self, cfg, mode='train'):
        self.cfg = cfg
        self.mode = mode
        # In real life, parse image lists here
        self.length = 100 # Dummy length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 1. Generate Dummy Input Image
        img = torch.randn(3, 640, 640)
        
        # 2. Generate Dummy Targets for all tasks
        targets = {}
        
        # Task 1: Detection (Standard YOLO format: class, x, y, w, h)
        # Dummy box loss for now (pre-computed assumption for loss wrapper)
        targets['box_loss'] = torch.tensor(0.5) 
        
        # Task 2: Segmentation (Class IDs map)
        targets['seg'] = torch.randint(0, 19, (640, 640)).float()
        
        # Task 3: Depth (Bin indices 0-99)
        targets['depth'] = torch.randint(0, 100, (640, 640)).float()
        
        # Task 4: SLAM (Heatmap 0-1)
        targets['slam_map'] = torch.rand(1, 640, 640)
        
        # Task 5: Track (ID)
        targets['track_id'] = torch.tensor(1)
        
        return img, targets

def create_loader(cfg, batch_size=4):
    dataset = UnifiedDataset(cfg)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
