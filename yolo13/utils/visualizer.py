import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt

class Visualizer:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hook_handles = []

    def hook_cnn_layers(self):
        """Hooks into the last C2f block of the backbone for Grad-CAM."""
        def forward_hook(module, input, output):
            self.activations = output
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]
            
        # Target the last C2f block in backbone (Index 8 in our config)
        target_layer = self.model.model[8] 
        self.hook_handles.append(target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(target_layer.register_full_backward_hook(backward_hook))

    def get_gradcam(self, img_tensor, target_class=0):
        """Computes Grad-CAM map."""
        self.model.eval()
        self.model.zero_grad()
        
        # Forward
        preds = self.model(img_tensor.unsqueeze(0))
        # Backward on specific head (e.g., Detection)
        # Simplified: Sum of segmentation map for gradients
        score = preds['segment'].sum()
        score.backward()
        
        # Compute CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap /= torch.max(heatmap)
        
        return heatmap.detach().cpu().numpy()

    def get_lnn_attention(self, img_tensor):
        """
        Visualizes LNN State Update Intensity.
        Since Tau is 1x1, we visualize the Feature Map magnitude at the LNN input.
        This shows 'where' the liquid state is evolving most aggressively.
        """
        lnn_features = None
        def hook_lnn(module, input, output):
            nonlocal lnn_features
            # The output of LNN is the new state. 
            # We visualize the magnitude of the state update.
            # output shape: [B, C, H, W]
            lnn_features = output
            
        # Target the first LNN block (Index 22 in config)
        lnn_layer = self.model.model[22] 
        handle = lnn_layer.register_forward_hook(hook_lnn)
        
        self.model(img_tensor.unsqueeze(0))
        handle.remove()
        
        # Calculate spatial magnitude: Mean across channels
        # shape: [B, H, W]
        att_map = torch.mean(lnn_features, dim=1).squeeze()
        
        # Normalize
        att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min())
        
        return att_map.detach().cpu().numpy()

    def plot_comparison(self, img, cam, lnn_att):
        plt.figure(figsize=(15, 5))
        
        # Input Image
        plt.subplot(1,3,1)
        plt.title("Input")
        plt.imshow(img.permute(1,2,0))
        plt.axis('off')
        
        # Grad-CAM
        plt.subplot(1,3,2)
        plt.title("CNN Grad-CAM (Spatial)")
        plt.imshow(cam, cmap='jet')
        plt.axis('off')
        
        # LNN Attention
        plt.subplot(1,3,3)
        plt.title("LNN State Intensity (Temporal)")
        # FIX: lnn_att is now [H, W], so we plot it directly
        plt.imshow(lnn_att, cmap='viridis')
        plt.axis('off')
        
        plt.savefig("attention_comparison.png")
        plt.show()
