import torch
import torch.nn as nn
import torch.nn.functional as F

class LiquidBlock(nn.Module):
    """
    Liquid Neural Network Block.
    Updated signature to accept (c1, c2) for compatibility with parser.
    """
    def __init__(self, c1, c2):
        super().__init__()
        # Ensure input and output channels match for residual connection
        assert c1 == c2, f"LiquidBlock expects c1==c2, got {c1}!={c2}"
        
        self.input_map = nn.Sequential(
            nn.Conv2d(c1, c1, 1),
            nn.BatchNorm2d(c1),
            nn.Tanh()
        )
        self.tau_map = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), 
            nn.Flatten(),
            nn.Linear(c1, c1),
            nn.Sigmoid() 
        )
        self.dt = 0.1 

    def forward(self, x):
        Input = self.input_map(x)
        B, C, H, W = x.shape
        tau = self.tau_map(x).view(B, C, 1, 1) + 0.01 
        
        dx = -(x - Input) / tau
        x_new = x + self.dt * dx
        
        return x_new

class CrossScaleAttention(nn.Module):
    def __init__(self, c1):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.conv(x))
