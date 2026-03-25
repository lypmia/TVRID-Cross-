import argparse
import os
import subprocess
import sys
from eval_score import load_rankings, load_meta, compute_metrics, filter_and_rerank

def run_gen(checkpoint, fusion_mode, track, data_root, labels_csv, output_file, device, eval_subdir, tta=False, score_fuse=False, score_fuse_alpha=0.7):
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    cmd = (
        f"python eval_generate.py --checkpoint \"{checkpoint}\" --fusion-mode {fusion_mode} "
        f"--track {track} --data-root \"{data_root}\" --labels-csv \"{labels_csv}\" "
        f"--output \"{output_file}\" --device {device} --rerank"
    )
    
    if eval_subdir:
        cmd += f" --eval-subdir {eval_subdir}"
    if tta:
        cmd += " --tta"
    if score_fuse:
        cmd += f" --score-fuse --score-fuse-alpha {score_fuse_alpha}"

    print(f"Generating rankings for {track}...")
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError:
        print(f"Error generating rankings for {track}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Validate model on validation set and calculate mAP/CMC.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--data-root", default="/data/lyp/data/DB_extracted", help="Path to data root")
    parser.add_argument("--labels-csv", default="/data/lyp/data/DB_extracted/valid_split.csv", help="Path to validation labels CSV")
    parser.add_argument("--output-dir", default="outputs_val", help="Directory to save ranking files")
    parser.add_argument("--device", default="cuda", help="Device to use")
    parser.add_argument("--eval-subdir", default="train", help="Subdirectory for images (train/test_public)")
    parser.add_argument(
        "--fusion-mode",
        default="reid_lightning",
        choices=["reid_lightning", "two_stream", "late", "alignment", "rgb_only", "depth_only", "cross_modal", "shared_private", "depth_distill"],
        help="Model class used when loading checkpoint",
    )
    parser.add_argument("--tta", action="store_true", help="Enable TTA in eval_generate")
    parser.add_argument("--score-fuse", action="store_true", help="Enable score fusion for cross track")
    parser.add_argument("--score-fuse-alpha", type=float, default=0.7, help="RGB weight for score fusion")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # STRATEGY: Use 'saai' mode for ALL tracks to evaluate max potential performance
    # In validate.py, we simulate the competition submission logic
    tracks = ["rgb", "depth", "cross"]
    track_maps = []
    
    print(f"Loading Ground Truth from {args.labels_csv}...")
    meta = load_meta(args.labels_csv)
    
    print("\n" + "="*50)
    print(f"VALIDATION REPORT (Using SAAI mode for ALL tracks)")
    print("="*50)

    for track_name in tracks:
        # Update Strategy (2026-01-23):
        # We use DISTINCT 'saai' modes for each track to avoid duplication.
        # - RGB Track: saai_rgb_zero (Force RGB + Zero Depth)
        # - Depth Track: saai_zero_depth (Force Zero RGB + Depth)
        # - Cross Track: saai_rgb_zero (Usually RGB Query -> Depth Gallery, but for simplicity we start with RGB dominant)
        #   Wait, Cross track needs careful handling. The competition is RGB query -> Depth gallery usually?
        #   Actually, Cross-modal track usually means matching between modalities.
        #   If we use 'saai' (standard), it will try to load both if available.
        #   Let's use 'saai_rgb_zero' for Cross to ensure we are using the RGB input side effectively if that's the query.
        #   BUT, if the gallery is Depth, we need to match against Depth.
        #   The safest bet for Cross (given we don't have separate query/gallery loaders here easily)
        #   is to use 'saai' (standard) which tries to load BOTH, or if missing, fills zero.
        #   However, to avoid the "Duplicate" issue, let's look at what we want:
        #   - RGB Track: Pure RGB info. -> saai_rgb_zero
        #   - Depth Track: Pure Depth info. -> saai_zero_depth
        #   - Cross Track: This is the tricky one. If we use 'saai', and data has both, it uses both.
        #     If data has only RGB, it's RGB+0. If only Depth, it's 0+Depth.
        #     The previous issue was likely that 'saai' loaded the same thing for everything.
        #     Let's stick to 'saai_rgb_zero' for RGB and 'saai_zero_depth' for Depth.
        #     For Cross, we can try 'saai' (standard) BUT we must ensure the data loader behavior distinguishes it.
        #     Actually, let's set Cross to 'saai' (standard) and see.
        
        if track_name == "rgb":
            actual_mode = "saai_rgb_zero"
        elif track_name == "depth":
            actual_mode = "saai_zero_depth"
        else: # cross
            actual_mode = "saai_rgb_zero" # For now, let's assume Cross is mainly RGB-driven or same as RGB for this codebase structure
            # Wait, if Cross is identical to RGB, that's also bad?
            # If we want Cross to be "Cross", maybe we should just use standard 'saai' 
            # and trust that the dataset split (which might be different?) handles it.
            # BUT, the user said "rankings_cross.csv and rankings_depth.csv are identical".
            # This implies Cross was running as Depth? Or Depth was running as Cross?
            # Ah, previously I set ALL to 'saai'.
            # If I set RGB -> saai_rgb_zero, Depth -> saai_zero_depth.
            # Then Cross should probably be 'saai' (try both).
            actual_mode = "saai"

        print(f"\n>>> Processing Track: {track_name.upper()} (using {actual_mode} mode)")
        
        # Output filename still matches the track name (e.g. rankings_rgb.csv)
        out_file = os.path.join(args.output_dir, f"rankings_{track_name}.csv")
        
        # Generate rankings using the powerful SAAI mode
        enable_score_fuse = args.score_fuse and track_name == "cross"
        run_gen(
            args.checkpoint,
            args.fusion_mode,
            actual_mode,
            args.data_root,
            args.labels_csv,
            out_file,
            args.device,
            args.eval_subdir,
            tta=args.tta,
            score_fuse=enable_score_fuse,
            score_fuse_alpha=args.score_fuse_alpha,
        )
        
        # Score rankings
        # Competition computes mAP over 3 scenarios and averages them.
        # We will replicate this logic to get the true "Track Overall mAP".
        scenarios = ("same_cam_cross_passage", "up_down_cross_passage", "flat_vs_others")
        
        rankings = load_rankings(out_file)
        
        scenario_maps = []
        print(f"  Scenarios:")
        for sc in scenarios:
            rows = filter_and_rerank(rankings, meta, sc)
            cmc, map_score, n_q = compute_metrics(rows, meta, [1])
            print(f"    - {sc}: mAP={map_score:.4f}, CMC@1={cmc.get('CMC@1', 0):.4f} (Queries: {n_q})")
            scenario_maps.append(map_score)
        
        track_overall_map = sum(scenario_maps) / len(scenario_maps) if scenario_maps else 0.0
        track_maps.append(track_overall_map)
        print(f"  [Track {track_name.upper()} Overall mAP]: {track_overall_map:.4f}")

    final_overall_map = sum(track_maps) / len(track_maps) if track_maps else 0.0
    print("\n" + "="*50)
    print(f"FINAL COMPETITION SCORE ESTIMATE")
    print("="*50)
    print(f"Overall mAP (Average of 3 Tracks): {final_overall_map:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
