import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from ST_TSA import SkeletonTSANet
from Build_Dataset import build_dataset
import wandb
from metrics import *
from thop import profile
import random


SEED = 3407  
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False     


wandb.init(
    project="skeleton_tsa_ablation_vanilla",  
    name="origin_model_ex3_seed3407",   
)


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


data_dir = '/home/featurize/data/NewDataset/ex3'  
batch_size = 32
train_loader, val_loader, test_loader, data_loader = build_dataset(device, data_dir, batch_size=batch_size)


model = SkeletonTSANet(joint_num=25).to(device)

model.apply(lambda m: model._init_weights() if hasattr(model, '_init_weights') else None)  

criterion = nn.MSELoss()


optimizer = torch.optim.AdamW(
    params=list(model.parameters()),  
    lr=1e-4,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=2, eta_min=1e-5)





model.eval()
dummy_x_pos = torch.randn(1, 100, 25, 3).to(device, dtype=torch.float32) 
dummy_x_ori = torch.randn(1, 100, 25, 4).to(device, dtype=torch.float32)

flops, params = profile(model, inputs=(dummy_x_pos, dummy_x_ori), verbose=False) 
gflops = flops / 1e9 


num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for x_pos, x_ori, y in train_loader:
        
        pred = model(x_pos, x_ori)
        loss = criterion(pred, y)
        train_loss += loss.item()

        
        optimizer.zero_grad()
        loss.backward()

        
        max_norm = max(0.5, 2.0 * (1 - epoch/num_epochs))  
        
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_norm,       
            
            norm_type=2         
        )

        
        optimizer.step()

    
    scheduler.step()
    train_loss /= len(train_loader)

    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x_pos, x_ori, y in val_loader:
            x_pos = x_pos.to(device, dtype=torch.float32) 
            x_ori = x_ori.to(device, dtype=torch.float32)
            pred = model(x_pos, x_ori)
            loss = criterion(pred, y)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    
    
    
    grads = [p.grad.data.norm(2).item() for p in model.parameters() if p.grad is not None]
    wandb.log({
        "epoch": epoch+1, 
        "train_loss": train_loss, 
        "val_loss": val_loss,
        "lr": optimizer.param_groups[0]['lr'],
        "grad_norm": np.mean(grads)
    })

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}')


model.eval()
test_loss = 0
actuals = []
forecasts = []
with torch.no_grad():
    for x_pos, x_ori, y in test_loader:
        x_pos = x_pos.to(device, dtype=torch.float32) 
        x_ori = x_ori.to(device, dtype=torch.float32)
        pred = model(x_pos, x_ori)
        loss = criterion(pred, y)
        test_loss += loss.item()
        actuals.extend(y.cpu().numpy())
        forecasts.extend(pred.cpu().numpy())

test_loss /= len(test_loader)


mad_value = mad(actuals, forecasts)
rmse_value = rmse(actuals, forecasts)
mape_value = mape(actuals, forecasts)

print(f'Test Loss: {test_loss:.4f}')
print(f'MAD: {mad_value:.4f}')
print(f'RMSE: {rmse_value:.4f}')
print(f'MAPE: {mape_value:.4f}')

wandb.log({
    "test_loss": test_loss,
    "MAD": mad_value,
    "RMSE": rmse_value,
    "MAPE": mape_value,
    "model_gflops": round(gflops, 2),   
    "total_parameters(M)": params / 1e6  
})
