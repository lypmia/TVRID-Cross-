import argparse
import os
from typing import Dict, List, Tuple

import lightning as L
import torch
from tqdm import tqdm

from utils.data import DataConfig, UnifiedReIDDataset, build_transforms
from utils.models import (
    CrossModalBaselineLightning,
    DualStreamAlignmentLightning,
    DualStreamLateFusionLightning,
    ReIDLightning,
    SharedPrivateLightning,
    SingleStreamReIDLightning,
    TwoStreamReIDLightning,
)
from utils.re_ranking import re_ranking


TRACKS = {
    "rgb": {"data_modality": "rgb", "query": "rgb", "gallery": "rgb"},
    "depth": {"data_modality": "depth", "query": "depth", "gallery": "depth"},
    "cross": {"data_modality": "rgbd", "query": "rgb", "gallery": "depth"},
    "saai": {"data_modality": "rgbd", "query": "rgbd", "gallery": "rgbd"},
    "saai_rgb_zero": {"data_modality": "saai_rgb_zero", "query": "rgbd", "gallery": "rgbd"},
    "saai_zero_depth": {"data_modality": "saai_zero_depth", "query": "rgbd", "gallery": "rgbd"},
}


def get_args():
    parser = argparse.ArgumentParser(description="Generate rankings on public test set")
    parser.add_argument("--checkpoint", required=True, help="Path to Lightning .ckpt checkpoint")
    parser.add_argument(
        "--fusion-mode",
        choices=[
            "reid_lightning",
            "two_stream",
            "late",
            "alignment",
            "rgb_only",
            "depth_only",
            "cross_modal",
            "shared_private",
        ],
        default="reid_lightning",
    )
    parser.add_argument("--track", choices=TRACKS.keys(), default="rgb")
    parser.add_argument("--data-root", default="data/DB_extracted", help="Root dataset directory")
    parser.add_argument("--labels-csv", default="data/DB_extracted/public_test_labels.csv", help="Public test CSV")
    parser.add_argument(
        "--eval-subdir",
        default=None,
        help="Override eval subdirectory (e.g., 'train' for a personal valid split)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="rankings.csv")
    parser.add_argument("--sequence-length", type=int, default=None, help="Override sequence length (optional)")
    parser.add_argument("--rerank", action="store_true", help="Enable k-reciprocal re-ranking")
    parser.add_argument("--score-fuse", action="store_true", help="Fuse RGB/Depth distance matrices when both are available")
    parser.add_argument("--score-fuse-alpha", type=float, default=0.7, help="RGB branch weight for score fusion")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--depth-3ch-encoding", action="store_true")
    parser.add_argument("--depth-hha-encoding", action="store_true")
    parser.add_argument("--depth-no-pseudo-color", action="store_true")
    parser.add_argument("--depth-suppress-background", action="store_true")
    parser.add_argument("--depth-mask-threshold", type=float, default=0.2)
    parser.add_argument("--depth-scale-mode", choices=["auto", "fixed"], default="fixed")
    parser.add_argument("--depth-scale-value", type=float, default=10000.0)
    return parser.parse_args()


@torch.no_grad()
def embed_dataset(
    model: L.LightningModule,
    dataset: UnifiedReIDDataset,
    track: str,
    batch_size: int,
    num_workers: int,
    device: str,
    collect_modal_features: bool = False,
) -> Tuple[List[str], List[str], torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    # Use provided batch_size
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    model.to(device)
    
    model.eval()

    query_mod = TRACKS[track]["query"]
    gallery_mod = TRACKS[track]["gallery"]

    ids: List[str] = []
    paths: List[str] = []
    query_embeds = []
    gallery_embeds = []
    query_rgb_embeds = []
    query_depth_embeds = []
    gallery_rgb_embeds = []
    gallery_depth_embeds = []

    def _encode(modality: str, x_rgb: torch.Tensor = None, x_depth: torch.Tensor = None) -> torch.Tensor:
        if modality == "rgbd":
            if x_rgb is None or x_depth is None:
                raise ValueError("rgbd modality requires both rgb and depth tensors")
            if hasattr(model, "encode"):
                return model.encode(x_rgb, "rgbd", x_depth=x_depth)
            if hasattr(model, "shared_rgb_encoder"):
                rgb_feat = model(x_rgb, modality="rgb")
                depth_feat = model(x_depth, modality="depth")
                return (rgb_feat + depth_feat) / 2.0
            if hasattr(model, "rgb_encoder") and hasattr(model, "depth_encoder"):
                rgb_feat = model.rgb_encoder(x_rgb)[1]
                depth_feat = model.depth_encoder(x_depth)[1]
                return (rgb_feat + depth_feat) / 2.0
            raise ValueError(f"Model {type(model).__name__} does not support rgbd inference")
        if modality == "rgb":
            if x_rgb is None:
                raise ValueError("rgb modality requires rgb tensor")
            if hasattr(model, "encode"):
                return model.encode(x_rgb, "rgb")
            if hasattr(model, "shared_rgb_encoder"):
                return model(x_rgb, modality="rgb")
            if hasattr(model, "rgb_encoder"):
                return model.rgb_encoder(x_rgb)[1]
            return model(x_rgb)
        if modality == "depth":
            if x_depth is None:
                raise ValueError("depth modality requires depth tensor")
            if hasattr(model, "encode"):
                return model.encode(x_depth, "depth")
            if hasattr(model, "shared_depth_encoder"):
                return model(x_depth, modality="depth")
            if hasattr(model, "depth_encoder"):
                return model.depth_encoder(x_depth)[1]
            return model(x_depth)
        raise ValueError(f"Unsupported modality: {modality}")

    def _coerce_ids(batch_ids) -> List[str]:
        if isinstance(batch_ids, torch.Tensor):
            if batch_ids.ndim == 0:
                return [str(batch_ids.item())]
            return [str(x) for x in batch_ids.tolist()]
        return [str(x) for x in batch_ids]

    debug_printed = False
    for batch in tqdm(loader, desc="Embedding test set"):
        ids.extend(_coerce_ids(batch["gallery_id"]))
        paths.extend(batch["path"])

        # batch entries are lists of tensors; stack them
        def _to_tensor_list(key):
            x = batch[key]
            if isinstance(x, list):
                return torch.stack(x).to(device)
            return x.to(device)

        def _get_inputs(modality):
            if modality == "rgbd":
                return _to_tensor_list("rgb"), _to_tensor_list("depth")
            return _to_tensor_list(modality), None

        # Determine if we have query/gallery data in this batch
        has_query = query_mod in batch
        if query_mod == "rgbd":
            has_query = "rgb" in batch and "depth" in batch

        has_gallery = gallery_mod in batch
        if gallery_mod == "rgbd":
            has_gallery = "rgb" in batch and "depth" in batch

        if has_query:
            x, d = _get_inputs(query_mod)
            
            # DEBUG: Check input images
            if not debug_printed:
                print(f"\n[DEBUG] Query Input - Shape: {x.shape}")
                print(f"[DEBUG] Query Input - Mean: {x.mean().item():.4f}, Std: {x.std().item():.4f}, Min: {x.min().item():.4f}, Max: {x.max().item():.4f}")
                if x.sum() == 0:
                    print("⚠️ WARNING: Input images are all ZEROS!")

            if query_mod == "depth":
                feat = _encode(query_mod, x_depth=x)
            elif query_mod == "rgb":
                feat = _encode(query_mod, x_rgb=x)
            else:
                feat = _encode(query_mod, x_rgb=x, x_depth=d)

            # DEBUG: Check feature content directly
            if not debug_printed:
                print(f"\n[DEBUG] First 2 feature vectors (first 10 dims):")
                print(feat[:2, :10].cpu().numpy())
                
                if feat.shape[0] > 1:
                    # Check distance between first two samples in the batch
                    diff = torch.norm(feat[0] - feat[1])
                    print(f"[DEBUG] L2 Distance between Sample 0 and Sample 1: {diff.item():.6f}")
                    if diff < 1e-6:
                        print("⚠️ CRITICAL: Different inputs produced IDENTICAL outputs!")
                
                print(f"[DEBUG] Output Stats - Mean: {feat.mean().item():.4f}, Std: {feat.std().item():.4f}")
                debug_printed = True

            # DEBUG PRINT
            if torch.isnan(feat).any():
                print(f"❌ [Query] NaN detected! Input stats: Min={x.min()}, Max={x.max()}")
            elif feat.sum() == 0:
                print(f"⚠️ [Query] All Zeros detected! Input stats: Min={x.min()}, Max={x.max()}")
            
            # Add L2 Normalization to prevent distance issues
            feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            query_embeds.append(feat)

            if collect_modal_features and "rgb" in batch and "depth" in batch:
                x_rgb = _to_tensor_list("rgb")
                x_depth = _to_tensor_list("depth")
                q_rgb = torch.nn.functional.normalize(_encode("rgb", x_rgb=x_rgb), p=2, dim=1)
                q_depth = torch.nn.functional.normalize(_encode("depth", x_depth=x_depth), p=2, dim=1)
                query_rgb_embeds.append(q_rgb)
                query_depth_embeds.append(q_depth)
        if has_gallery:
            x, d = _get_inputs(gallery_mod)
            
            # DEBUG: Check input images
            if not debug_printed:
                print(f"\n[DEBUG] Gallery Input - Shape: {x.shape}")
                print(f"[DEBUG] Gallery Input - Mean: {x.mean().item():.4f}, Std: {x.std().item():.4f}, Min: {x.min().item():.4f}, Max: {x.max().item():.4f}")

            if gallery_mod == "depth":
                feat = _encode(gallery_mod, x_depth=x)
            elif gallery_mod == "rgb":
                feat = _encode(gallery_mod, x_rgb=x)
            else:
                feat = _encode(gallery_mod, x_rgb=x, x_depth=d)

            # DEBUG: Check output features
            if not debug_printed:
                print(f"[DEBUG] Gallery Output Features - Shape: {feat.shape}")
                print(f"[DEBUG] Gallery Output Features - Mean: {feat.mean().item():.4f}, Std: {feat.std().item():.4f}")
                if feat.std() < 1e-4:
                    print("⚠️ WARNING: Features have extremely low variance (Model Collapse?)")
                debug_printed = True

            # DEBUG PRINT
            if torch.isnan(feat).any():
                print(f"❌ [Gallery] NaN detected! Input stats: Min={x.min()}, Max={x.max()}")
            elif feat.sum() == 0:
                print(f"⚠️ [Gallery] All Zeros detected! Input stats: Min={x.min()}, Max={x.max()}")

            # Add L2 Normalization to prevent distance issues
            feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            gallery_embeds.append(feat)

            if collect_modal_features and "rgb" in batch and "depth" in batch:
                x_rgb = _to_tensor_list("rgb")
                x_depth = _to_tensor_list("depth")
                g_rgb = torch.nn.functional.normalize(_encode("rgb", x_rgb=x_rgb), p=2, dim=1)
                g_depth = torch.nn.functional.normalize(_encode("depth", x_depth=x_depth), p=2, dim=1)
                gallery_rgb_embeds.append(g_rgb)
                gallery_depth_embeds.append(g_depth)

    query_mat = torch.cat(query_embeds, dim=0)
    gallery_mat = torch.cat(gallery_embeds, dim=0)

    # Final check for safety
    if torch.isnan(query_mat).any() or torch.isnan(gallery_mat).any():
        print("⚠️ Warning: NaNs detected in embeddings! Filling with zeros.")
        query_mat = torch.nan_to_num(query_mat, nan=0.0)
        gallery_mat = torch.nan_to_num(gallery_mat, nan=0.0)

    modal_features: Dict[str, torch.Tensor] = {}
    if collect_modal_features and query_rgb_embeds and query_depth_embeds and gallery_rgb_embeds and gallery_depth_embeds:
        modal_features["query_rgb"] = torch.cat(query_rgb_embeds, dim=0)
        modal_features["query_depth"] = torch.cat(query_depth_embeds, dim=0)
        modal_features["gallery_rgb"] = torch.cat(gallery_rgb_embeds, dim=0)
        modal_features["gallery_depth"] = torch.cat(gallery_depth_embeds, dim=0)
    return ids, paths, query_mat, gallery_mat, modal_features


def build_rankings(
    ids: List[str],
    paths: List[str],
    query_mat: torch.Tensor,
    gallery_mat: torch.Tensor,
    use_rerank: bool = False,
    score_fuse: bool = False,
    score_fuse_alpha: float = 0.7,
    modal_features: Dict[str, torch.Tensor] = None,
) -> List[Dict[str, str]]:
    def _compute_dist(name: str, qmat: torch.Tensor, gmat: torch.Tensor) -> torch.Tensor:
        print(f"Computing {name} distance stats...")
        raw_sim = torch.mm(qmat, gmat.t())
        raw_dist = 1 - raw_sim
        print(f"[DEBUG] {name} Raw Cosine Distance - Min: {raw_dist.min().item():.4f}, Max: {raw_dist.max().item():.4f}, Mean: {raw_dist.mean().item():.4f}")
        if use_rerank:
            print(f"Applying k-reciprocal re-ranking for {name}...")
            d = re_ranking(qmat.float(), gmat.float())
            d = torch.from_numpy(d)
            print(f"[DEBUG] {name} Re-ranked Distance - Min: {d.min().item():.4f}, Max: {d.max().item():.4f}, Mean: {d.mean().item():.4f}")
            return d
        return torch.cdist(qmat.float(), gmat.float()).cpu()

    can_fuse = (
        score_fuse
        and modal_features is not None
        and all(k in modal_features for k in ("query_rgb", "query_depth", "gallery_rgb", "gallery_depth"))
    )

    if can_fuse:
        alpha = max(0.0, min(1.0, float(score_fuse_alpha)))
        print(f"Applying score fusion with alpha={alpha:.3f}")
        d_rgb = _compute_dist("RGB", modal_features["query_rgb"], modal_features["gallery_rgb"])
        d_depth = _compute_dist("Depth", modal_features["query_depth"], modal_features["gallery_depth"])
        dists = alpha * d_rgb + (1.0 - alpha) * d_depth
        print(f"[DEBUG] Fused Distance - Min: {dists.min().item():.4f}, Max: {dists.max().item():.4f}, Mean: {dists.mean().item():.4f}")
    else:
        dists = _compute_dist("Primary", query_mat, gallery_mat)

    results: List[Dict[str, str]] = []
    for i, qid in enumerate(ids):
        row = dists[i]
        sorted_idx = torch.argsort(row)
        rank = 1
        for g_idx in sorted_idx.tolist():
            gid = ids[g_idx]
            # STRICT Competition Rule: Skip self-match (same ID AND same image path)
            # In official testing, Query and Gallery are disjoint sets, so this check is redundant but safe.
            # However, if your test set has overlaps (e.g. locally validating), this is crucial.
            # More strictly, we should skip if query_path == gallery_path.
            if paths[i] == paths[g_idx]:
                continue
                
            results.append(
                {
                    "query_gallery_id": qid,
                    "query_path": paths[i],
                    "gallery_id": gid,
                    "gallery_path": paths[g_idx],
                    "rank": rank,
                    "distance": float(row[g_idx].item()),
                }
            )
            rank += 1
    return results


def main():
    args = get_args()
    track_cfg = TRACKS[args.track]

    data_cfg = DataConfig(
        data_root=args.data_root,
        labels_csv=args.labels_csv,
        modality=track_cfg["data_modality"],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    if args.depth_hha_encoding:
        data_cfg.depth_hha_encoding = True
        data_cfg.depth_3ch_encoding = True
    if args.depth_3ch_encoding:
        data_cfg.depth_3ch_encoding = True
    if args.depth_no_pseudo_color:
        data_cfg.depth_pseudo_color = False
    if args.depth_suppress_background:
        data_cfg.depth_suppress_background = True
    data_cfg.depth_mask_threshold = args.depth_mask_threshold
    data_cfg.depth_scale_mode = args.depth_scale_mode
    data_cfg.depth_scale_value = args.depth_scale_value
    transforms = build_transforms(data_cfg, train=False)
    import pandas as pd
    df = pd.read_csv(data_cfg.labels_csv)
    dataset = UnifiedReIDDataset(
        df=df,
        root=data_cfg.data_root,
        transforms=transforms,
        modality=data_cfg.modality,
        depth_pseudo_color=data_cfg.depth_pseudo_color,
        depth_suppress_background=data_cfg.depth_suppress_background,
        depth_wavelet_input=data_cfg.depth_wavelet_input,
    )

    # Load Checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    model_cls = {
        "reid_lightning": ReIDLightning,
        "two_stream": TwoStreamReIDLightning,
        "late": DualStreamLateFusionLightning,
        "alignment": DualStreamAlignmentLightning,
        "rgb_only": SingleStreamReIDLightning,
        "depth_only": SingleStreamReIDLightning,
        "cross_modal": CrossModalBaselineLightning,
        "shared_private": SharedPrivateLightning,
    }[args.fusion_mode]
    try:
        model = model_cls.load_from_checkpoint(args.checkpoint, map_location=args.device, strict=True)
    except Exception:
        model = model_cls.load_from_checkpoint(args.checkpoint, map_location=args.device, strict=False)

    ids, paths, query_mat, gallery_mat, modal_features = embed_dataset(
        model=model,
        dataset=dataset,
        track=args.track,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        collect_modal_features=args.score_fuse,
    )

    rankings = build_rankings(
        ids,
        paths,
        query_mat,
        gallery_mat,
        use_rerank=args.rerank,
        score_fuse=args.score_fuse,
        score_fuse_alpha=args.score_fuse_alpha,
        modal_features=modal_features,
    )

    import csv

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_gallery_id", "query_path", "gallery_id", "gallery_path", "rank", "distance"],
        )
        writer.writeheader()
        writer.writerows(rankings)
    print(f"Wrote {len(rankings)} rows to {args.output}")


if __name__ == "__main__":
    main()
