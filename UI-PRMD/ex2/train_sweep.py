import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from ST_TSA import SkeletonTSANet
from Build_Dataset import build_dataset
import wandb
from metrics import *



class EarlyStopper:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_mad = float('inf')
    
    def early_stop(self, val_mad):
        if val_mad < self.best_mad - self.min_delta:
            self.best_mad = val_mad
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def train():
    
    run = wandb.init(mode="offline")
    
    
    config = run.config
    
    
    print("Current configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    data_dir = '/home/featurize/data/Data and Scores csv'
    train_loader, val_loader, test_loader, _ = build_dataset(
        device=device,
        data_dir=data_dir,
        batch_size=int(config.batch_size)
    )
    
    
    model = SkeletonTSANet(joint_num=39).to(device)
    
    
    optimizers = {
        "adam": Adam,
        "adamw": AdamW,
        "sgd": SGD
    }
    
    if config.optimizer == "adam":
        
        optimizer = Adam(
            model.parameters(),
            lr=0.001,  
            betas=(0.9, 0.999),  
            weight_decay=1e-4  
        )
    elif config.optimizer == "adamw":
        optimizer = AdamW(
            model.parameters(),
            lr=0.001,
            betas=(0.9, 0.999),
            weight_decay=1e-4
        )
    elif config.optimizer == "sgd":
        
        optimizer = SGD(
            model.parameters(),
            lr=0.01,  
            momentum=0.9,  
            nesterov=True,  
            weight_decay=1e-4
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            patience=5,  
            factor=0.5
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.optimizer}")

    
    if config.optimizer != "sgd":
        if config.scheduler_type == "cosine":
            
            t0 = int(config.get("T_0", 10))
            t_mult = int(config.get("T_mult", 1))
            print(f"Using CosineAnnealingWarmRestarts with T_0={t0}, T_mult={t_mult}")
            
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=t0,
                T_mult=t_mult)
        elif config.scheduler_type == "step":
            
            step_size = int(config.get("step_size", 4))
            step_gamma = float(config.get("step_gamma", 0.7))
            print(f"Using StepLR with step_size={step_size}, gamma={step_gamma}")
            
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=step_size,
                gamma=step_gamma)

    
    criterion = nn.MSELoss()
    
    
    patience = int(config.get('early_stop_patience', 10))
    min_delta = float(config.get('early_stop_delta', 0.001))
    print(f"Using EarlyStopper with patience={patience}, min_delta={min_delta}")
    
    early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
    
    
    epochs = int(config.get('epochs', 100))
    print(f"Training for {epochs} epochs")

    for epoch in range(epochs):
        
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

            
            grad_clip = float(config.get('grad_clip', 0.5))
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip
            )
            
            optimizer.step()

        train_loss /= len(train_loader)

        
        model.eval()
        val_loss = 0
        actuals = []  
        forecasts = []  
        with torch.no_grad():
            for x_ori, y in val_loader:
                x_ori = x_ori.to(device)
                y = y.float().to(device)
        
                pred = model(x_ori)
                loss = criterion(pred.squeeze(), y.squeeze())
                val_loss += loss.item()
                
                
                actuals.extend(y.cpu().numpy().flatten())  
                forecasts.extend(pred.squeeze().cpu().numpy().flatten())
        
        val_loss /= len(val_loader)
        val_mad = mad(actuals, forecasts)  

        
        if early_stopper.early_stop(val_mad):
            print(f"🚨 Early stopping at epoch {epoch+1} | Best MAD: {early_stopper.best_mad:.4f}")
            break

        
        if scheduler:  
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        else:
            print("⚠️ No scheduler initialized")
        
        print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}, Val MAD: {val_mad:.4f}')

        
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mad": val_mad,  
            "lr": optimizer.param_groups[0]['lr']
        })

    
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

if __name__ == "__main__":
    wandb.agent(
        sweep_id="151xqi5p",  
        function=train,
        count=200  
    )
