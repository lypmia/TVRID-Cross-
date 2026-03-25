import torch
import os
import argparse
import sys
from lightning import LightningModule
from utils.models import ReIDLightning
import numpy as np

def check_checkpoint(ckpt_path):
    print(f"\n=== Checking Checkpoint: {ckpt_path} ===")
    if not os.path.exists(ckpt_path):
        print("Error: Checkpoint file not found!")
        return

    try:
        # Load checkpoint directly with torch to inspect state_dict without initializing model
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["state_dict"]
        
        print(f"Epoch: {checkpoint.get('epoch', 'Unknown')}")
        print(f"Global Step: {checkpoint.get('global_step', 'Unknown')}")
        
        has_nan = False
        nan_keys = []
        
        print("\nChecking for NaN/Inf in weights...")
        for key, tensor in state_dict.items():
            if torch.isnan(tensor).any():
                has_nan = True
                nan_keys.append(key)
                print(f"!! NaN found in: {key}")
            elif torch.isinf(tensor).any():
                print(f"!! Inf found in: {key}")
                
        if not has_nan:
            print("✅ No NaN weights found in state_dict.")
        else:
            print(f"❌ Found NaN in {len(nan_keys)} layers.")
            print("This confirms the model exploded during training. You MUST retrain.")
            
    except Exception as e:
        print(f"Error loading checkpoint: {e}")

def check_data(data_root):
    print(f"\n=== Checking Data at: {data_root} ===")
    if not os.path.exists(data_root):
        print("Error: Data root not found!")
        return

    # Try to find a depth image
    train_dir = os.path.join(data_root, "train")
    if not os.path.exists(train_dir):
        print(f"train directory not found in {data_root}")
        return

    from PIL import Image
    
    count = 0
    zeros_count = 0
    for root, _, files in os.walk(train_dir):
        for f in files:
            if "_depth" in f and f.endswith(".png"):
                path = os.path.join(root, f)
                try:
                    img = Image.open(path)
                    arr = np.array(img)
                    
                    if arr.max() == 0:
                        zeros_count += 1
                        print(f"⚠️ Warning: Found all-zero depth image: {f}")
                    
                    if count < 5:
                        print(f"Depth Image {f}: shape={arr.shape}, min={arr.min()}, max={arr.max()}, dtype={arr.dtype}")
                    
                    count += 1
                    if count >= 20: break
                except Exception as e:
                    print(f"Error reading {f}: {e}")
        if count >= 20: break
        
    if count == 0:
        print("No depth images found.")
    else:
        print(f"Checked {count} depth images. {zeros_count} were all zeros.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Path to checkpoint")
    parser.add_argument("--data-root", default="data/DB_extracted", help="Path to data")
    args = parser.parse_args()
    
    if args.checkpoint:
        check_checkpoint(args.checkpoint)
    
    check_data(args.data_root)

if __name__ == "__main__":
    main()
