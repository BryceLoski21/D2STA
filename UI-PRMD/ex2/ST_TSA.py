import torch
import torch.nn as nn
import torch.nn.functional as F
from STGCN import STGCN
from TSA import SkeletonTSA



class SkeletonTSANet(nn.Module):
    def __init__(self, joint_num=39, num_classes=1, drop_rate=0.2):  
        super().__init__()
        self.stgcn = STGCN(joint_num=joint_num)
        
        
        self.norm = nn.LayerNorm(256)        
        
        self.tsa_layers = nn.ModuleList([
            SkeletonTSA(in_channels=256, groups=6)  
            for _ in range(2)
        ])
        
        self.regressor = nn.Sequential(
            nn.Linear(256, 128),  
            nn.ReLU(),
            
            
            nn.Linear(128, num_classes)
        )

            
        

    
    
    
    
    
    
    
    
    
    
    
    


    def forward(self, x_ori):

        
        x = self.stgcn(x_ori)
        
        
        x = self.norm(x)

        
        for tsa in self.tsa_layers:
            x = tsa(x)
        
        
        x = x.mean(dim=[1, 2])  

        
        
        
        

        return self.regressor(x)
