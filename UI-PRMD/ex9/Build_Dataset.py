import random
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from data_processing import DataLoader

def build_dataset(device, data_dir, batch_size=32):
    """Build PyTorch data loaders for STGCN model
    
    Args:
        device (torch.device): Training device (CPU/GPU)
        data_dir (str): Path to data directory
        batch_size (int): Batch size, default 32
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    class STGCNDataset(Dataset):
        """Custom dataset for STGCN model"""
        def __init__(self, ori_data, labels):
            
            self.ori_data = ori_data
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.ori_data[idx], self.labels[idx]

    
    loader = DataLoader(data_dir)
    ori_data, labels = loader.load_data()

    
    dataseed = random.randint(0, 10000)
    SEED = 3407 
    
    def seed_worker(worker_id):
        worker_seed = SEED
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    print(f"Random seed: {dataseed}")
    
    
    ori_train, ori_temp, y_train, y_temp = train_test_split(
        ori_data, labels,
        test_size=0.2,
        random_state=dataseed,
        shuffle=True
    )
    
    
    ori_val, ori_test, y_val, y_test = train_test_split(
        ori_temp, y_temp,
        test_size=0.5,
        random_state=dataseed,
        shuffle=True
    )

    
    train_dataset = STGCNDataset(ori_train, y_train)
    val_dataset = STGCNDataset(ori_val, y_val)
    test_dataset = STGCNDataset(ori_test, y_test)

    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
        
        
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True
        
        
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader, loader
