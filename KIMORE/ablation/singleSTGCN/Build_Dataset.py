import random
import numpy as np

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch

from data_processing import Data_Loader

from sklearn.model_selection import train_test_split



class CustomDataset(Dataset):
    def __init__(self, features_pos, features_ori, labels):
        self.features_pos = features_pos  
        self.features_ori = features_ori  
        self.labels = labels              

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.features_pos[idx].float(), 
            self.features_ori[idx].float(),
            self.labels[idx].float()
        )
    
    
    
    
    
    
    
    




def build_dataset(device, data_dir, batch_size=32):
    data_loader = Data_Loader(data_dir)
    
    SEED = 5430 
    
    def seed_worker(worker_id):
        worker_seed = SEED
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    
    
    train_x1, test_x1, train_x2, test_x2, train_y, test_y = train_test_split(
        data_loader.scaled_x1,
        data_loader.scaled_x2,
        data_loader.scaled_y, 
        test_size=0.2, 
        random_state=SEED,
        shuffle=True,
        stratify=data_loader.scaled_y
    )
    
    
    train_x1, val_x1, train_x2, val_x2, train_y, val_y = train_test_split(
        train_x1, train_x2, train_y, 
        test_size=0.155, 
        random_state=SEED,
        shuffle=True,
        stratify=train_y
    )

    
    train_x1, val_x1, test_x1, train_x2, val_x2, test_x2, train_y, val_y, test_y = \
        torch.from_numpy(train_x1), torch.from_numpy(val_x1), torch.from_numpy(test_x1), \
        torch.from_numpy(train_x2), torch.from_numpy(val_x2), torch.from_numpy(test_x2), \
        torch.from_numpy(train_y), torch.from_numpy(val_y), torch.from_numpy(test_y)

    
    train_x1, val_x1, test_x1, train_x2, val_x2, test_x2, train_y, val_y, test_y = \
        train_x1.to(device), val_x1.to(device), test_x1.to(device), \
        train_x2.to(device), val_x2.to(device), test_x2.to(device), \
        train_y.to(device), val_y.to(device), test_y.to(device)

    
    train_dataset = CustomDataset(train_x1, train_x2, train_y)
    val_dataset = CustomDataset(val_x1, val_x2, val_y)
    test_dataset = CustomDataset(test_x1, test_x2, test_y)

    
    
    
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(SEED)  
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(SEED)
    )
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    
    return train_loader, val_loader, test_loader, data_loader
