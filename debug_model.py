import torch
import lightning as L
from utils.models import ReIDLightning
import sys
import os

def check_weights(ckpt_path):
    print(f"🔍 Checking checkpoint: {ckpt_path}")
    if not os.path.exists(ckpt_path):
        print("❌ Checkpoint file not found!")
        return

    try:
        # Load checkpoint directly to avoid instantiation issues if possible, 
        # but instantiating is better to check mapped weights
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["state_dict"]
        
        nan_keys = []
        zero_keys = []
        
        print(f"📊 Total parameters: {len(state_dict)}")
        
        for k, v in state_dict.items():
            if torch.isnan(v).any():
                nan_keys.append(k)
            if v.sum() == 0:
                zero_keys.append(k)
                
        if nan_keys:
            print(f"❌ FOUND {len(nan_keys)} PARAMETERS WITH NaN VALUES!")
            print("Examples:", nan_keys[:5])
            print("This explains why outputs are NaN. The model training diverged.")
        else:
            print("✅ No NaN parameters found in state_dict.")
            
        if zero_keys:
            print(f"⚠️ Found {len(zero_keys)} parameters with all Zeros.")
            # Some buffers might be zero, that's fine.
            
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")

if __name__ == "__main__":
    # Default path from user logs
    ckpt = "/data/lyp/compation/ICPR-2026-TVRID-main/lightning_logs/version_35/checkpoints/best-checkpoint-epoch=75-val/mAP=0.85.ckpt"
    if len(sys.argv) > 1:
        ckpt = sys.argv[1]
    check_weights(ckpt)
