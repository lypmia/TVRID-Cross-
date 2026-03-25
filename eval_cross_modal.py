import argparse
import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from evaluate_paired import EvalPairedDataset
from utils.models import CrossModalBaselineLightning, SharedPrivateLightning

def infer_model_type(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state_dict = ckpt.get('state_dict', {})
    if any(k.startswith('shared_rgb_encoder.') or k.startswith('private_rgb_encoder.') for k in state_dict.keys()):
        return 'shared_private'
    if any(k.startswith('rgb_encoder.') or k.startswith('depth_encoder.') for k in state_dict.keys()):
        return 'cross_modal'
    return 'unknown'

def load_eval_model(ckpt_path, model_type):
    if model_type == 'shared_private':
        try:
            model = SharedPrivateLightning.load_from_checkpoint(ckpt_path, map_location='cpu', strict=True)
            return model
        except Exception:
            return SharedPrivateLightning.load_from_checkpoint(ckpt_path, map_location='cpu', strict=False)
    if model_type == 'cross_modal':
        try:
            model = CrossModalBaselineLightning.load_from_checkpoint(ckpt_path, map_location='cpu', strict=True)
            return model
        except Exception:
            return CrossModalBaselineLightning.load_from_checkpoint(ckpt_path, map_location='cpu', strict=False)
    raise ValueError(f"Cannot infer model type from checkpoint: {ckpt_path}")

def extract_cross_modal_features(model, dataloader, device, eval_mode='fused'):
    model.eval()
    model.to(device)
    
    rgb_features = []
    depth_features = []
    labels = []
    cam_ids = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting CM Features"):
            rgb = batch['rgb'].to(device)
            depth = batch['depth'].to(device)
            
            # Handle different model types
            if hasattr(model, 'shared_rgb_encoder'):
                # For Shared-Private model, we support testing different branches to verify representation learning
                if eval_mode == 'fused':
                    f_rgb = model(rgb, modality='rgb')
                    f_depth = model(depth, modality='depth')
                elif eval_mode == 'shared_only':
                    f_rgb = model.shared_rgb_encoder(rgb)[1]
                    f_depth = model.shared_depth_encoder(depth)[1]
                elif eval_mode == 'private_only':
                    f_rgb = model.private_rgb_encoder(rgb)[1]
                    f_depth = model.private_depth_encoder(depth)[1]
                else:
                    raise ValueError(f"Unknown sp_eval_mode: {eval_mode}")
            else:
                # CrossModalBaseline
                f_rgb = model.rgb_encoder(rgb)[1]
                f_depth = model.depth_encoder(depth)[1]
                
            f_rgb = torch.nn.functional.normalize(f_rgb, p=2, dim=1)
            f_depth = torch.nn.functional.normalize(f_depth, p=2, dim=1)
            
            rgb_features.append(f_rgb.cpu())
            depth_features.append(f_depth.cpu())
            labels.extend(batch['label'].cpu().numpy())
            
            paths = batch['path']
            cids = []
            for p in paths:
                # BIWI camera/scenario ID
                if 'Still' in p: cids.append(0)
                elif 'Walking' in p: cids.append(1)
                else:
                    # Fallback for RobotPKU or other datasets
                    # Assume cam_id is somehow available or just 0
                    cids.append(batch.get('cam_id', torch.zeros(len(paths)))[len(cids)].item() if 'cam_id' in batch else 0)
            cam_ids.extend(cids)
            
    rgb_features = torch.cat(rgb_features, dim=0)
    depth_features = torch.cat(depth_features, dim=0)
    return rgb_features, depth_features, np.array(labels), np.array(cam_ids)

def compute_cross_modal_metrics(q_features, g_features, q_labels, g_labels, q_cam_ids, g_cam_ids):
    num_q = len(q_labels)
    num_g = len(g_labels)
    mAP = 0.0
    CMC = np.zeros(num_g)
    valid_queries = 0
    
    chunk_size = 1000
    for i in tqdm(range(0, num_q, chunk_size), desc="Metrics"):
        end = min(i + chunk_size, num_q)
        # q_features: [chunk, dim], g_features: [num_g, dim]
        dist_mat = 1 - torch.mm(q_features[i:end], g_features.t()).numpy()
        
        # Ensure arrays
        q_labels_arr = np.array(q_labels)
        g_labels_arr = np.array(g_labels)
        q_cam_ids_arr = np.array(q_cam_ids)
        g_cam_ids_arr = np.array(g_cam_ids)
        
        for q_idx_in_chunk in range(end - i):
            q_idx = i + q_idx_in_chunk
            q_pid = q_labels_arr[q_idx]
            q_cam = q_cam_ids_arr[q_idx]
            
            order = np.argsort(dist_mat[q_idx_in_chunk])
            matches = (g_labels_arr[order] == q_pid)
            
            # In Late Fusion / Single Modal eval, we only removed `order == q_idx` to prevent self-matching.
            # In Cross-Modal eval, Query is RGB, Gallery is Depth.
            # Query `i` and Gallery `i` correspond to the EXACT SAME paired frame (same timestamp, same pose).
            # If we don't remove `order == q_idx`, the model just matches the paired frame, 
            # which is artificially easy and not a true retrieval task.
            # BUT if we DO remove it, we are forcing the model to find the SAME person in a DIFFERENT frame across modalities.
            remove = np.zeros_like(matches, dtype=bool)
            remove[order == q_idx] = True # Always remove exact paired frame
            
            keep = ~remove
            matches = matches[keep]
            
            if not np.any(matches):
                continue
                
            valid_queries += 1
            
            # Find the index of the first match
            first_match_idx = np.where(matches == True)[0]
            if len(first_match_idx) > 0:
                # Add 1 to all positions from first_match_idx onwards
                CMC[first_match_idx[0]:] += 1
            
            num_rel = np.sum(matches)
            tmp_cmc = matches.cumsum()
            tmp_cmc = [x / (j + 1.) for j, x in enumerate(tmp_cmc)]
            tmp_cmc = np.asarray(tmp_cmc) * matches
            AP = tmp_cmc.sum() / num_rel
            mAP += AP
            
    if valid_queries > 0:
        mAP /= valid_queries
        CMC /= valid_queries
    return mAP, CMC[0], CMC[4], CMC[9]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help="Path to checkpoint")
    parser.add_argument('--csv', type=str, default='paired_csv/RobotPKU_paired_test.csv')
    parser.add_argument('--data_root', type=str, default='/data/lyp/data')
    parser.add_argument('--sp_eval_mode', type=str, default='fused', choices=['fused', 'shared_only', 'private_only'], help="Evaluation mode for Shared-Private model")
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint {args.ckpt} not found!")
        return

    model_type = infer_model_type(args.ckpt)
    model = load_eval_model(args.ckpt, model_type)
    if model_type == 'shared_private':
        print(f"Loading SharedPrivate model from {args.ckpt}...")
        print(f"Evaluation mode: {args.sp_eval_mode}")
    else:
        print(f"Loading CrossModalBaseline model from {args.ckpt}...")
    
    dataset = EvalPairedDataset(args.csv, args.data_root)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # Use sp_eval_mode from args
    eval_mode = getattr(args, 'sp_eval_mode', 'fused') if model_type == 'shared_private' else 'fused'
    f_rgb, f_depth, lbl, cids = extract_cross_modal_features(model, dataloader, device, eval_mode)
    
    # Evaluate
    print("\n--- RGB to Depth ---")
    mAP_r2d, r1_r2d, r5_r2d, r10_r2d = compute_cross_modal_metrics(f_rgb, f_depth, lbl, lbl, cids, cids)
    
    print("\n--- Depth to RGB ---")
    mAP_d2r, r1_d2r, r5_d2r, r10_d2r = compute_cross_modal_metrics(f_depth, f_rgb, lbl, lbl, cids, cids)

    print("\n" + "="*60)
    print(f"Results for Cross-Modal Baseline")
    print(f"Checkpoint: {args.ckpt}")
    print("="*60)
    print(f"| Mode        | Rank-1 | Rank-5 | Rank-10 | mAP    |")
    print(f"|-------------|-------:|-------:|--------:|-------:|")
    print(f"| RGB->Depth  | {r1_r2d:.4f} | {r5_r2d:.4f} | {r10_r2d:.4f}  | {mAP_r2d:.4f} |")
    print(f"| Depth->RGB  | {r1_d2r:.4f} | {r5_d2r:.4f} | {r10_d2r:.4f}  | {mAP_d2r:.4f} |")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()
