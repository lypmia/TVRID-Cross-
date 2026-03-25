import torch
import os
import argparse
import sys
from utils.models import ReIDLightning
from utils.data import UnifiedReIDDataset, DataConfig, build_transforms
from torch.utils.data import DataLoader
import numpy as np

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/DB_extracted")
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint}...")
    try:
        # Load on CPU first to avoid OOM if GPU is busy, then move to GPU
        model = ReIDLightning.load_from_checkpoint(args.checkpoint)
        model.eval()
        if torch.cuda.is_available():
            model.cuda()
            device = "cuda"
        else:
            device = "cpu"
        print(f"Model loaded on {device}.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print("Model loaded. Checking Depth Encoder...")
    
    # Create a small dataset
    # We use 'depth' modality to isolate depth issues
    data_cfg = DataConfig(root=args.data_root, modality="depth", val_mode="eval")
    rgb_t, depth_t = build_transforms(data_cfg.transforms)
    
    # Use public_test_labels.csv as it is used for generation
    csv_path = os.path.join(args.data_root, "public_test_labels.csv")
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return

    dataset = UnifiedReIDDataset(
        csv_path=csv_path,
        root=args.data_root,
        modality="depth",
        mode="eval",
        rgb_transform=rgb_t,
        depth_transform=depth_t
    )
    
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    print("Running inference on ALL Depth batches to find NaNs...")
    
    all_feats = []
    
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if "depth" not in batch:
                continue

            imgs = batch["depth"].to(device)
            
            try:
                feats = model.encode(imgs, "depth")
                
                if torch.isnan(feats).any():
                    print(f"❌ CRITICAL ERROR: Batch {i} contains NaN features!")
                    # Find specific image
                    for j in range(feats.shape[0]):
                        if torch.isnan(feats[j]).any():
                            print(f"  -> Bad Image Index: {j} in batch {i}")
                            print(f"  -> Path: {batch['path'][j]}")
                    break
                
                if (feats.sum(dim=1) == 0).any():
                     print(f"⚠️ WARNING: Batch {i} contains Zero-Vector features!")
                
                all_feats.append(feats.cpu())
                
            except Exception as e:
                print(f"Inference error at batch {i}: {e}")
                break
                
            if i % 10 == 0:
                print(f"Processed {i} batches...", end="\r")

    if all_feats:
        all_feats = torch.cat(all_feats, dim=0)
        print(f"\nFinished. Total features: {all_feats.shape}")
        print(f"Overall min={all_feats.min()}, max={all_feats.max()}, mean={all_feats.mean()}")
        
        # Test cdist
        print("Testing distance calculation (self-dist)...")
        # Take first 100
        sample = all_feats[:100].to(device)
        dists = torch.cdist(sample.float(), sample.float())
        print(f"Dist matrix stats: min={dists.min()}, max={dists.max()}")
        if torch.isnan(dists).any():
            print("❌ Dist matrix has NaNs!")
        else:
            print("✅ Dist matrix is valid.")

if __name__ == "__main__":
    main()
