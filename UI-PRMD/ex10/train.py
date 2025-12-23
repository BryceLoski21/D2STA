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













wandb.init(
    project="ex10_final",       
    name="lr1e1_epo100_decay0_b1_dual_mom0_drop0_cos_scaled",   
    
    
    
)

config = wandb.config



device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


data_dir = '/home/featurize/data/Data and Scores csv'  
batch_size = 1
train_loader, val_loader, test_loader, data_loader = build_dataset(device, data_dir, batch_size=batch_size)


model = SkeletonTSANet(joint_num=39).to(device)


criterion = nn.MSELoss()







optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1,
    
    
)






scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)


num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for x_ori, y in train_loader:
        
        x_ori = x_ori.to(device)
        y = y.float().to(device)

        
        pred = model(x_ori)
        loss = criterion(pred.squeeze(), y.squeeze())
        train_loss += loss.item()

        
        optimizer.zero_grad()
        loss.backward()

        
        
        
        
        
        
        
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()

    
    scheduler.step()
    train_loss /= len(train_loader)

    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x_ori, y in val_loader:
            
            x_ori = x_ori.to(device)
            y = y.float().to(device)

            pred = model(x_ori)
            loss = criterion(pred.squeeze(), y.squeeze())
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
    for x_ori, y in test_loader:
        
        x_ori = x_ori.to(device)
        y = y.float().to(device)

        pred = model(x_ori)
        loss = criterion(pred.squeeze(), y.squeeze())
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
    "MAPE": mape_value
    
    
})
