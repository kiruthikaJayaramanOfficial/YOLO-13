import torch
import torch.nn as nn
from yolo13.models.yolo import BaseModel

def export_onnx():
    print("📦 Starting Export Process...")
    
    # 1. Load the Model
    device = torch.device('cpu') # Exporting is safer on CPU
    model = BaseModel(cfg='yolo13/configs/yolo13_architecture.yaml').to(device)
    model.eval()
    
    # 2. Create Dummy Input (1 Image, 3 Channels, 640x640)
    dummy_input = torch.randn(1, 3, 640, 640).to(device)
    
    # 3. Wrapper to Flatten Outputs
    # ONNX does not support Dictionaries. We must flatten the output to a Tuple.
    class ONNXWrapper(nn.Module):
        def __init__(self, m): 
            super().__init__()
            self.m = m
            
        def forward(self, x):
            o = self.m(x)
            # We explicitly extract the tensors we want
            # Detection head usually returns a list of 3 scales
            det0 = o['detect'][0]
            det1 = o['detect'][1]
            det2 = o['detect'][2]
            
            # Other heads
            seg = o['segment']
            depth = o['depth']
            slam_score = o['slam_score']
            slam_desc = o['slam_desc']
            track = o['track']
            
            return det0, det1, det2, seg, depth, slam_score, slam_desc, track

    print("   Wrapping model for ONNX compatibility...")
    wrapped_model = ONNXWrapper(model)
    
    # 4. Export
    output_file = "yolo13_multitask.onnx"
    print(f"   Tracing model to {output_file}...")
    
    torch.onnx.export(
        wrapped_model,
        dummy_input,
        output_file,
        opset_version=12,
        do_constant_folding=True,
        input_names=['images'],
        output_names=[
            'det_small', 'det_medium', 'det_large', # 3 Detection scales
            'segmentation_map',
            'depth_map', 
            'slam_score', 'slam_desc', 
            'track_embedding'
        ]
    )
    print(f"✅ Success! Model saved as '{output_file}'")
    
    # 5. Verify Size
    import os
    size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"   Model Size: {size_mb:.2f} MB")

if __name__ == "__main__":
    export_onnx()
