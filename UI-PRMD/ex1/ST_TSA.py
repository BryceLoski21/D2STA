import torch
import torch.nn as nn
import torch.nn.functional as F
from STGCN import STGCN
from TSA import SkeletonTSA



class SkeletonTSANet(nn.Module):
    def __init__(self, joint_num=39, num_classes=1):  
        super().__init__()
        self.stgcn = STGCN(joint_num=joint_num)
        
        
        self.norm = nn.LayerNorm(512)        
        
        self.tsa_layers = nn.ModuleList([
            SkeletonTSA(in_channels=512, groups=6)  
            for _ in range(2)
        ])
        
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),  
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
