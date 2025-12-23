import torch.nn as nn
import torch.nn.functional as F

class VanillaTSA(nn.Module):
    """原始多头自注意力版本（无动态分组）"""
    def __init__(self, in_channels=512, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        
        self.qkv = nn.Linear(in_channels, 3 * in_channels)
        
        
        self.out_linear = nn.Linear(in_channels, in_channels)
        
    def forward(self, x):
        
        B, T, V, C = x.shape
        qkv = self.qkv(x).view(B, T*V, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  

        
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        
        
        x = (attn @ v).transpose(1, 2).reshape(B, T, V, C)
        
        
        x = self.out_linear(x) + x
        return x
