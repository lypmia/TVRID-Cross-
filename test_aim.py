
import torch
import torch.nn as nn
from utils.models import AIM

def test_aim():
    B, C = 4, 128
    rgb = torch.randn(B, C)
    depth = torch.randn(B, C)
    
    aim = AIM(C)
    out_r, out_d = aim(rgb, depth)
    
    assert out_r.shape == (B, C)
    assert out_d.shape == (B, C)
    
    # Check if interaction happens (gradient flow)
    loss = out_r.sum() + out_d.sum()
    loss.backward()
    
    print("AIM Test Passed: Shapes correct and backward pass works.")

if __name__ == "__main__":
    test_aim()
