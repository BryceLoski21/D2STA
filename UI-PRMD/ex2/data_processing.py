import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

class DataLoader:
    """Load and process pos and ori data for STGCN model"""
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.joint_count = 39  
        self.time_steps = 194  
        
        self.ori_channel = 3  
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load pos and ori data with labels"""
        
        ori_correct = pd.read_csv(os.path.join(self.data_dir, 'Correct_data_S2.csv'), header=None).values
        
        
        
        
        
        
        
        
        
        
        labels_correct = pd.read_csv(os.path.join(self.data_dir, 'Correct_score_S2.csv'), header=None).values
        

        
        
        
        
        
        
        ori_data = ori_correct
        labels = labels_correct
        
        
        
        
        

        
        
        

        
        labels = labels.astype(np.float32)

        
        
        

        
        
        ori_data = ori_data.reshape(-1, self.ori_channel, self.time_steps, self.joint_count) 
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        ori_data = torch.FloatTensor(ori_data)
        labels = torch.FloatTensor(labels)
        
        return ori_data, labels
