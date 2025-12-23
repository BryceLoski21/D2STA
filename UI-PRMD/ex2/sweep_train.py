import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from ST_TSA import SkeletonTSANet
from Build_Dataset import build_dataset
import wandb
from metrics import *
import random
import os


class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super(CombinedLoss, self).__init__()
        self.alpha = alpha
        self.mae_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
    def forward(self, pred, target):
        mae = self.mae_loss(pred, target)
        mse = self.mse_loss(pred, target)
        return self.alpha * mae + (1 - self.alpha) * mse


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(42)


run = wandb.init(
    project="uiprmd_ex2_sweep",
    name=None,  
    config={
        
        "learning_rate": 2e-4,
        "weight_decay": 5e-4,
        "grad_clip_max_norm": 0.5,
        "dropout_rate": 0.2,
        "batch_size": 16,
        "loss_function": "mse",
        "huber_beta": 0.5,
        "combined_alpha": 0.5,
        "optimizer": "adamw",
        "scheduler_t0": 20,
        "scheduler_t_mult": 2,
        "scheduler_eta_min": 1e-5,
        "num_epochs": 100
    }
)


config = wandb.config


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


data_dir = '/home/featurize/data/Data and Scores csv'  
train_loader, val_loader, test_loader, data_loader = build_dataset(device, data_dir, batch_size=config.batch_size)


model = SkeletonTSANet(joint_num=39, dropout_rate=config.dropout_rate).to(device)


if config.loss_function == "mse":
    criterion = nn.MSELoss()
elif config.loss_function == "mae":
    criterion = nn.L1Loss()
elif config.loss_function == "huber":
    criterion = nn.SmoothL1Loss(beta=config.huber_beta)
elif config.loss_function == "combined":
    criterion = CombinedLoss(alpha=config.combined_alpha)
else:
    criterion = nn.MSELoss()  


if config.optimizer == "adamw":
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
elif config.optimizer == "adam":
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
elif config.optimizer == "sgd":
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=0.9,
        weight_decay=config.weight_decay
    )
else:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )


scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, 
    T_0=config.scheduler_t0, 
    T_mult=config.scheduler_t_mult, 
    eta_min=config.scheduler_eta_min
)


num_epochs = config.num_epochs
best_val_mad = float('inf')
best_model_state = None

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

        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_max_norm)

        
        optimizer.step()

    
    scheduler.step()
    train_loss /= len(train_loader)

    
    model.eval()
    val_loss = 0
    val_actuals = []
    val_forecasts = []
    
    with torch.no_grad():
        for x_ori, y in val_loader:
            x_ori = x_ori.to(device)
            y = y.float().to(device)

            pred = model(x_ori)
            loss = criterion(pred.squeeze(), y.squeeze())
            val_loss += loss.item()
            
            val_actuals.extend(y.cpu().numpy())
            val_forecasts.extend(pred.squeeze().cpu().numpy())

    val_loss /= len(val_loader)
    
    
    val_mad = mad(val_actuals, val_forecasts)
    
    
    if val_mad < best_val_mad:
        best_val_mad = val_mad
        best_model_state = model.state_dict().copy()

    
    grads = [p.grad.data.norm(2).item() for p in model.parameters() if p.grad is not None]
    
    
    wandb.log({
        "epoch": epoch+1, 
        "train_loss": train_loss, 
        "val_loss": val_loss,
        "val_mad": val_mad,
        "lr": optimizer.param_groups[0]['lr'],
        "grad_norm": np.mean(grads) if grads else 0
    })

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val MAD: {val_mad:.4f}')
    
    
    if val_mad <= 0.01:
        print(f"目标MAD值已达到: {val_mad:.4f} <= 0.01，提前停止训练")
        break


if best_model_state is not None:
    model.load_state_dict(best_model_state)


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
        forecasts.extend(pred.squeeze().cpu().numpy())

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
    "best_val_mad": best_val_mad
})


if best_model_state is not None:
    model_save_path = os.path.join(wandb.run.dir, "best_model.pth")
    torch.save(best_model_state, model_save_path)
    wandb.save(model_save_path)

wandb.finish()
