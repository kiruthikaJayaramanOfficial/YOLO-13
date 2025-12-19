import torch
import torch.nn as nn
import yaml
from pathlib import Path
from copy import deepcopy
import ast

# Import Standard Blocks
from yolo13.models.common import Conv, Bottleneck, C2f, SPPF, Concat
# Import Custom LNN
from yolo13.models.custom_layers import LiquidBlock
# Import Heads
from yolo13.models.heads import DetectHead, SegmentHead, DepthHead, SLAMHead, TrackHead

def parse_model(d, ch, verbose=True):
    """Parses a YOLO model YAML dictionary into a PyTorch model."""
    
    # Parsing parameters
    nc, gd, gw, act = d['nc'], d['depth_multiple'], d['width_multiple'], d.get('activation')
    
    # Extract specific task parameters
    depth_bins = d.get('depth_bins', 100)
    slam_features = d.get('slam_features', 256)
    track_embedding = d.get('track_embedding', 512)

    if act:
        Conv.default_act = eval(act)

    layers, save, c2 = [], [], ch[-1]
    
    network_layout = d['backbone'] + d['head']

    for i, (f, n, m, args) in enumerate(network_layout):
        try:
            m = eval(m) if isinstance(m, str) else m 
        except NameError:
            pass 

        for j, a in enumerate(args):
            if isinstance(a, str):
                # Try to find variable in local scope or in the dictionary 'd'
                if a in locals():
                    args[j] = locals()[a]
                elif a in d:
                    args[j] = d[a]
                else:
                    try:
                        args[j] = ast.literal_eval(a)
                    except:
                        pass

        n = max(round(n * gd), 1) if n > 1 else n

        if m in (Conv, Bottleneck, SPPF, C2f, LiquidBlock):
            c1, c2 = ch[f], args[0]
            if c2 != nc and c2 != depth_bins and c2 != slam_features and c2 != track_embedding: 
                c2 = int(c2 * gw)

            args = [c1, c2, *args[1:]]
            if m in (C2f, Bottleneck):
                args.insert(2, n)
                n = 1
        elif m is nn.Upsample:
            c2 = ch[f]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in (DetectHead, SegmentHead, DepthHead, SLAMHead, TrackHead):
            if isinstance(f, list):
                c1 = [ch[x] for x in f]
            else:
                c1 = ch[f]
            args = [c1, *args] 
            c2 = 0 
        else:
            c2 = ch[f]

        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        
        t = str(m)[8:-2].replace('__main__.', '')
        m_.i, m_.f, m_.type = i, f, t
        
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0: ch = []
        ch.append(c2)
    
    return nn.Sequential(*layers), sorted(save)

class BaseModel(nn.Module):
    def __init__(self, cfg='yolo13/configs/yolo13_architecture.yaml', ch=3, verbose=True):
        super().__init__()
        self.yaml_file = Path(cfg).name
        with open(cfg) as f: self.yaml = yaml.safe_load(f)

        scale = self.yaml.get('scales')['n']
        self.yaml['depth_multiple'] = scale[0]
        self.yaml['width_multiple'] = scale[1]
        
        self.model, self.save = parse_model(deepcopy(self.yaml), [ch], verbose=verbose)

    def forward(self, x):
        y, outputs = [], {}
        
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
            
            if m.type == 'yolo13.models.heads.DetectHead':
                outputs['detect'] = x
            elif m.type == 'yolo13.models.heads.SegmentHead':
                outputs['segment'] = x
            elif m.type == 'yolo13.models.heads.DepthHead':
                outputs['depth'] = x
            elif m.type == 'yolo13.models.heads.SLAMHead':
                outputs['slam_score'], outputs['slam_desc'] = x
            elif m.type == 'yolo13.models.heads.TrackHead':
                outputs['track'] = x
                
        return outputs
