import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
from utils.data import DataConfig, UnifiedReIDDataset, build_transforms
from utils.models import TwoStreamReIDLightning, ReIDLightning
from utils.rerank import re_ranking

def load_model(ckpt_path, stream='rgb'):
    print(f"Loading {ckpt_path} for {stream} stream...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        model = TwoStreamReIDLightning.load_from_checkpoint(ckpt_path, map_location=device)
        return model.rgb_encoder.eval().to(device) if stream == 'rgb' else model.depth_encoder.eval().to(device)
    except:
        model = ReIDLightning.load_from_checkpoint(ckpt_path, map_location=device)
        return model.encoder.eval().to(device)

@torch.no_grad()
def extract_features(model, loader, device, modality='rgb', tta=False):
    features, labels, camids, gallery_ids, paths = [], [], [], [], []
    for batch in tqdm(loader, desc=f"Extracting {modality}"):
        imgs = batch['rgb'].to(device) if modality == 'rgb' else batch['depth'].to(device)
        
        def get_f(im):
            out = model(im)
            return out[1] if isinstance(out, tuple) else out

        if tta:
            f1, f2 = get_f(imgs), get_f(torch.flip(imgs, [3]))
            feat = (f1 + f2) / 2
        else:
            feat = get_f(imgs)
            
        feat = F.normalize(feat, p=2, dim=1)
        features.append(feat.cpu())
        labels.extend(batch['label'].tolist())
        camids.extend(batch['camid'].tolist())
        gallery_ids.extend(batch.get('raw_gallery_id', batch['gallery_id'].tolist()))
        paths.extend(batch['path'])
        
    return torch.cat(features, dim=0), np.array(labels), np.array(camids), np.array(gallery_ids), paths

def compute_dist(feat1, feat2):
    return (1 - torch.mm(feat1, feat2.t())).cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rgb-ckpt', type=str, required=True)
    parser.add_argument('--depth-ckpt', type=str, required=True)
    parser.add_argument('--data-root', type=str, default='/data/lyp/data/DB_extracted/test_public')
    parser.add_argument('--labels-csv', type=str, default='/data/lyp/data/DB_extracted/public_test_labels.csv')
    parser.add_argument('--output-dir', type=str, default='outputs_pseudo_gen')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data
    data_cfg = DataConfig(data_root=args.data_root, labels_csv=args.labels_csv, batch_size=32, modality="rgbd")
    transforms = build_transforms(data_cfg, train=False)
    df = pd.read_csv(args.labels_csv)
    ds = UnifiedReIDDataset(df, args.data_root, transforms, modality="rgbd")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    
    # Models
    rgb_model, depth_model = load_model(args.rgb_ckpt, 'rgb'), load_model(args.depth_ckpt, 'depth')
    
    # Extract
    qf_rgb, _, _, gids, paths = extract_features(rgb_model, loader, device, 'rgb', tta=True)
    qf_depth, _, _, _, _ = extract_features(depth_model, loader, device, 'depth', tta=True)
    
    # Fuse & Rerank
    dist_mat = 0.5 * compute_dist(qf_rgb, qf_rgb) + 0.5 * compute_dist(qf_depth, qf_depth)
    f_fused = F.normalize(0.5 * qf_rgb + 0.5 * qf_depth, p=2, dim=1)
    dist_mat_rerank = re_ranking(f_fused.numpy(), f_fused.numpy(), k1=20, k2=6, lambda_value=0.3)
    
    # Save for Pseudo-labeling
    # We need: path, gallery_id, distance to top-1 (excluding self)
    num_samples = dist_mat_rerank.shape[0]
    indices = np.argsort(dist_mat_rerank, axis=1)
    
    pseudo_data = []
    for i in tqdm(range(num_samples), desc="Generating Pseudo Pairs"):
        # Top-1 excluding self
        top1_idx = indices[i][1] if indices[i][0] == i else indices[i][0]
        dist = dist_mat_rerank[i, top1_idx]
        
        pseudo_data.append({
            'path_a': paths[i],
            'gid_a': gids[i],
            'path_b': paths[top1_idx],
            'gid_b': gids[top1_idx],
            'dist': dist
        })
        
    pd.DataFrame(pseudo_data).to_csv(os.path.join(args.output_dir, 'pseudo_raw.csv'), index=False)
    print(f"Pseudo raw data saved to {args.output_dir}/pseudo_raw.csv")

if __name__ == '__main__':
    main()
