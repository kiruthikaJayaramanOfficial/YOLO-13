import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from yolo13.models.yolo import BaseModel
from yolo13.data.corruption import apply_noise
from yolo13.utils.metrics import compute_iou, compute_depth_rmse
from yolo13.utils.visualizer import Visualizer

def run_benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🧪 Starting Robustness Benchmark on {device}...")
    
    # 1. Load Model
    model = BaseModel(cfg='yolo13/configs/yolo13_architecture.yaml').to(device)
    viz = Visualizer(model)
    
    # 2. Test Scenarios
    scenarios = ['clean', 'blur', 'fog', 'dark']
    results = {}
    
    # Dummy Validation Image
    base_img = torch.rand(3, 640, 640)
    
    # Dummy Targets [Batch, H, W]
    target_seg = torch.randint(0, 19, (1, 640, 640)).to(device)
    target_depth = torch.randint(0, 100, (1, 640, 640)).to(device)
    
    model.eval() 
    
    for scenario in scenarios:
        print(f"   ► Testing Scenario: {scenario.upper()}")
        
        # Inject Noise
        noisy_img = apply_noise(base_img, scenario).to(device)
        
        # Inference
        with torch.no_grad():
            preds = model(noisy_img.unsqueeze(0))
        
        # Resize Predictions to match Target
        pred_seg = preds['segment']
        if pred_seg.shape[-2:] != target_seg.shape[-2:]:
            pred_seg = F.interpolate(pred_seg, size=target_seg.shape[-2:], mode='bilinear', align_corners=False)
            
        pred_depth = preds['depth']
        if pred_depth.shape[-2:] != target_depth.shape[-2:]:
            pred_depth = F.interpolate(pred_depth, size=target_depth.shape[-2:], mode='bilinear', align_corners=False)
        
        # Compute Metrics
        iou = compute_iou(pred_seg, target_seg)
        rmse = compute_depth_rmse(pred_depth, target_depth)
        
        results[scenario] = {'mIoU': iou, 'Depth_RMSE': rmse}
        
        # Generate Visualization
        if scenario == 'clean' or scenario == 'fog':
            print(f"     📸 Generating Attention Maps for {scenario}...")
            try:
                # ENABLE GRAD for CAM (Standard requires grad)
                with torch.set_grad_enabled(True):
                    # Hook
                    viz.hook_cnn_layers()
                    
                    # Pass tensor ON DEVICE (Fix is here: removed .cpu())
                    cam = viz.get_gradcam(noisy_img) 
                    lnn_att = viz.get_lnn_attention(noisy_img)
                    
                    # Move to CPU only for plotting
                    viz.plot_comparison(noisy_img.cpu(), cam, lnn_att)
                    
                    # Cleanup
                    for handle in viz.hook_handles: handle.remove()
                    viz.hook_handles = []
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"     ⚠️ Visualization skipped: {e}")

    print("\n🏆 FINAL RESULTS:")
    print(f"{'Scenario':<10} | {'mIoU':<10} | {'RMSE':<10}")
    print("-" * 35)
    for k, v in results.items():
        print(f"{k:<10} | {v['mIoU']:.4f}     | {v['Depth_RMSE']:.4f}")

if __name__ == "__main__":
    run_benchmark()
