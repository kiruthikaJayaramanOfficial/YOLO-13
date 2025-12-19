import torch
import torch.optim as optim
from yolo13.models.yolo import BaseModel
from yolo13.loss.multitask_loss import MultiTaskLoss
from yolo13.data.loader import create_loader
import yaml

def train():
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on {device}")
    
    # 2. Model
    model = BaseModel(cfg='yolo13/configs/yolo13_architecture.yaml').to(device)
    
    # 3. Loss (Include model params AND loss uncertainty params in optimizer)
    loss_fn = MultiTaskLoss(model).to(device)
    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = optim.AdamW(params, lr=0.001)
    
    # 4. Data
    with open('yolo13/configs/yolo13_data.yaml') as f: data_cfg = yaml.safe_load(f)
    loader = create_loader(data_cfg, batch_size=2)
    
    # 5. Loop
    model.train()
    for epoch in range(5): # Short run for demo
        total_loss = 0
        for i, (imgs, targets) in enumerate(loader):
            imgs = imgs.to(device)
            # Move all targets to device
            targets = {k: v.to(device) for k, v in targets.items()}
            
            # Forward
            preds = model(imgs)
            
            # Loss
            loss, indiv_losses = loss_fn.compute_loss(preds, targets)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Ep {epoch} | Batch {i} | Loss {loss.item():.4f} | Weights: {loss_fn.log_vars.data.cpu().numpy()}")

if __name__ == '__main__':
    train()
