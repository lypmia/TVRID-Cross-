import torch
import sys
import os

def inspect_checkpoint(ckpt_path):
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    print(f"Loading checkpoint: {ckpt_path}")
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    state_dict = checkpoint["state_dict"]

    depth_keys = [k for k in state_dict.keys() if "depth_encoder" in k]
    print(f"Found {len(depth_keys)} keys for depth_encoder")
    
    if len(depth_keys) > 0:
        print("\n--- First 20 Depth Encoder Keys ---")
        for k in depth_keys[:20]:
            print(k)
        print("-----------------------------------")
    
    # Check embedding layers
    keys_to_check = [
        "saai_model.depth_encoder.feature_extractor.0.weight",
        "saai_model.depth_encoder.embedding_layer.0.weight", # Linear
        "saai_model.depth_encoder.embedding_layer.0.bias",
        "saai_model.depth_encoder.embedding_layer.2.weight", # Linear
        "saai_model.depth_encoder.embedding_layer.2.bias",
    ]

    print("\n--- Inspecting Depth Encoder Embedding Layers ---")
    for k in keys_to_check:
        if k in state_dict:
            w = state_dict[k]
            print(f"\n[{k}]")
            print(f"  Shape: {w.shape}")
            print(f"  Mean: {w.float().mean().item():.6f}")
            print(f"  Std:  {w.float().std().item():.6f}")
            if w.numel() > 0:
                print(f"  Min:  {w.min().item():.6f}")
                print(f"  Max:  {w.max().item():.6f}")
            
            if w.sum() == 0:
                print("  ⚠️ ALL ZEROS! (Signal Cutoff)")
            elif w.std() < 1e-6:
                print("  ⚠️ ALMOST CONSTANT!")
        else:
            print(f"\n[{k}] NOT FOUND")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_depth_weights.py <path_to_checkpoint>")
    else:
        inspect_checkpoint(sys.argv[1])
