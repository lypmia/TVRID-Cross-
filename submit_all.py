import os
import argparse
import subprocess
import sys
from pathlib import Path

def run_command(cmd):
    print(f"Running: {cmd}")
    subprocess.check_call(cmd, shell=True)

def main():
    parser = argparse.ArgumentParser(description="Generate submission files for all tracks using one SAAI checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to the .ckpt file")
    parser.add_argument("--data-root", default="data/DB_extracted", help="Path to dataset root")
    parser.add_argument("--output-dir", default="submission", help="Directory to save results")
    parser.add_argument("--device", default="cuda", help="Device to use")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint).absolute()
    data_root = Path(args.data_root).absolute()
    output_dir = Path(args.output_dir).absolute()
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # ---------------------------------------------------------
    # Auto-find checkpoint logic
    # ---------------------------------------------------------
    # 1. If user provided a non-existent file but the directory exists, try to help
    if not ckpt_path.exists() and ckpt_path.parent.exists() and ckpt_path.parent.is_dir():
        print(f"⚠️ File '{ckpt_path.name}' not found. Searching in directory: {ckpt_path.parent}")
        ckpt_path = ckpt_path.parent

    # 2. If path is a directory, search for .ckpt files
    if ckpt_path.is_dir():
        print(f"📂 Checkpoint is a directory. Searching for .ckpt files...")
        # Check current dir and 'checkpoints' subdir
        candidates = list(ckpt_path.glob("*.ckpt"))
        if not candidates and (ckpt_path / "checkpoints").exists():
            candidates = list((ckpt_path / "checkpoints").glob("*.ckpt"))
        
        if not candidates:
             print(f"❌ Error: No .ckpt files found in {ckpt_path}")
             sys.exit(1)
             
        # Heuristic: Prefer "best", then "last", then others
        best_ckpt = None
        last_ckpt = None
        for c in candidates:
            if "best" in c.name:
                best_ckpt = c
            elif "last" in c.name:
                last_ckpt = c
        
        if best_ckpt:
            ckpt_path = best_ckpt
            print(f"✅ Auto-selected BEST checkpoint: {ckpt_path.name}")
        elif last_ckpt:
            ckpt_path = last_ckpt
            print(f"⚠️ 'best' not found. Using LAST checkpoint: {ckpt_path.name}")
        else:
            ckpt_path = candidates[0]
            print(f"⚠️ Neither 'best' nor 'last' found. Using: {ckpt_path.name}")

    if not ckpt_path.exists():
        print(f"⚠️ Warning: Checkpoint path not found locally: {ckpt_path}")
        print("   Proceeding anyway (assuming path is valid in the execution environment)...")
        # sys.exit(1) # Don't exit, let the subprocess handle it
    # ---------------------------------------------------------

    # Construct absolute path to labels CSV
    labels_csv = data_root / "public_test_labels.csv"

    print(f"🚀 Starting Full Evaluation using Checkpoint: {ckpt_path.name}")
    print(f"📂 Data Root: {data_root}")
    print(f"📋 Labels CSV: {labels_csv}")
    print(f"💾 Output Directory: {output_dir}")

    # 1. RGB Track (Using SAAI Fusion Mode - RGB ONLY)
    print("\n[1/3] Generating RGB Track Rankings (Using SAAI RGB Mode)...")
    run_command(f'python eval_generate.py --checkpoint "{ckpt_path}" --track saai_rgb_zero --data-root "{data_root}" --labels-csv "{labels_csv}" --output "{output_dir / "rankings_rgb.csv"}" --device {args.device}')
    
    # 2. Depth Track (Using SAAI Fusion Mode - DEPTH ONLY)
    print("\n[2/3] Generating Depth Track Rankings (Using SAAI Depth Mode)...")
    run_command(f'python eval_generate.py --checkpoint "{ckpt_path}" --track saai_zero_depth --data-root "{data_root}" --labels-csv "{labels_csv}" --output "{output_dir / "rankings_depth.csv"}" --device {args.device}')
    
    # 3. Cross-Modal Track (Using SAAI Fusion Mode - STANDARD)
    # Using 'saai' allows the model to see whatever is available (RGB or Depth).
    # If the test set has specific modalities for Cross track, this will pick them up.
    print("\n[3/3] Generating Cross-Modal Track Rankings (Using SAAI Standard Mode)...")
    run_command(f'python eval_generate.py --checkpoint "{ckpt_path}" --track saai --data-root "{data_root}" --labels-csv "{labels_csv}" --output "{output_dir / "rankings_cross.csv"}" --device {args.device}')

    print(f"\n🎉 All done! Submission files are in: {output_dir}")
    print(f"   - rankings_rgb.csv")
    print(f"   - rankings_depth.csv")
    print(f"   - rankings_cross.csv")

if __name__ == "__main__":
    main()
