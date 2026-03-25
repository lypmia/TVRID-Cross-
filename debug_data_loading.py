import torch
from utils.data import UnifiedReIDDataset, DataConfig, build_transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

def debug_data_loading(data_root, labels_csv, eval_subdir):
    print(f"🔍 Checking data loading from: {data_root}")
    print(f"📋 Labels CSV: {labels_csv}")
    
    if not os.path.exists(data_root):
        print("❌ Data root does not exist!")
        return
    if not os.path.exists(labels_csv):
        print("❌ Labels CSV does not exist!")
        return

    # Config
    data_cfg = DataConfig(
        root=data_root,
        eval_csv=labels_csv,
        modality="depth",  # Focus on DEPTH
        val_mode="eval",
    )
    
    # Builds transforms
    rgb_t, depth_t = build_transforms(data_cfg.transforms)
    
    # Dataset
    try:
        dataset = UnifiedReIDDataset(
            csv_path=data_cfg.eval_csv,
            root=data_cfg.root,
            modality="depth",
            mode="eval",
            sequence=data_cfg.sequence,
            rgb_transform=rgb_t,
            depth_transform=depth_t,
            eval_subdir=eval_subdir,
            # val_mode="eval" # Removed incorrect argument
        )
        print(f"✅ Dataset initialized. Size: {len(dataset)}")
    except Exception as e:
        print(f"❌ Failed to init dataset: {e}")
        return

    # Loader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    try:
        print("🔄 Trying to load a batch...")
        batch = next(iter(loader))
        depth_imgs = batch["depth"] # List of tensors or tensor
        
        if isinstance(depth_imgs, list):
            depth_imgs = torch.stack(depth_imgs)
            
        print(f"📦 Batch shape: {depth_imgs.shape}")
        print(f"📊 Stats: Min={depth_imgs.min()}, Max={depth_imgs.max()}, Mean={depth_imgs.mean()}")
        
        if torch.isnan(depth_imgs).any():
            print("❌ Loaded data contains NaNs!")
        elif depth_imgs.sum() == 0:
            print("⚠️ Loaded data is all Zeros! (Check image paths or normalization)")
        else:
            print("✅ Data looks valid (non-zero, non-NaN).")
            
        # Check paths
        print("📂 Sample paths:", batch["path"][:2])
        
    except Exception as e:
        print(f"❌ Error during loading: {e}")

if __name__ == "__main__":
    root = "/data/lyp/data/DB_extracted"
    csv = "/data/lyp/data/DB_extracted/public_test_labels.csv"
    eval_subdir = "test_public"
    if len(sys.argv) > 2:
        root = sys.argv[1]
        csv = sys.argv[2]
    if len(sys.argv) > 3:
        eval_subdir = sys.argv[3]
        
    debug_data_loading(root, csv, eval_subdir)
