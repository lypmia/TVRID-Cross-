import argparse
import os
import subprocess
import sys
import zipfile

def run_command(cmd):
    print(f"Running: {cmd}")
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Generate all competition rankings (RGB, Depth, Cross) using a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained model checkpoint (.ckpt)")
    parser.add_argument("--data-root", default="/data/lyp/data/DB_extracted", help="Path to data root")
    parser.add_argument("--labels-csv", default="/data/lyp/data/DB_extracted/public_test_labels.csv", help="Path to test labels CSV (public_test_labels.csv for submission, or a validation split)")
    parser.add_argument("--output-dir", default="outputs", help="Directory to save results")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda/cpu)")
    parser.add_argument("--no-rerank", action="store_true", help="Disable k-reciprocal re-ranking (enabled by default)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Map output filename suffix to the actual track mode to use
    # Correct mapping: Use specific track modes for each submission file
    track_mapping = {
        "rgb": "rgb",
        "depth": "depth",
        "cross": "cross"  # Explicitly use 'cross' mode (RGB->Depth) to avoid duplication with Depth track
    }
    generated_files = []
    
    for suffix, mode in track_mapping.items():
        print(f"\n=== Generating Rankings for {suffix.upper()} (using {mode.upper()} mode) ===")
        filename = f"rankings_{suffix}.csv"
        output_file = os.path.join(args.output_dir, filename)
        
        # Construct the command calling eval_generate.py
        cmd = (
            f"python eval_generate.py "
            f"--checkpoint \"{args.checkpoint}\" "
            f"--track {mode} "
            f"--data-root \"{args.data_root}\" "
            f"--labels-csv \"{args.labels_csv}\" "
            f"--output \"{output_file}\" "
            f"--device {args.device}"
        )
        
        if not args.no_rerank:
            cmd += " --rerank"
        
        run_command(cmd)
        generated_files.append(filename)

    # Create Submission ZIP
    zip_path = os.path.join(args.output_dir, "submission.zip")
    print(f"\n=== Creating Submission ZIP: {zip_path} ===")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for filename in generated_files:
            file_path = os.path.join(args.output_dir, filename)
            if os.path.exists(file_path):
                # Add file to zip with arcname (filename only, no directory prefix)
                zf.write(file_path, arcname=filename)
                print(f"Added: {filename}")
            else:
                print(f"Error: {filename} not found!")

    print(f"\n[Success] Submission file created: {zip_path}")
    print("Files included:")
    for f in generated_files:
        print(f" - {f}")
    
    print("\nYou can now upload 'submission.zip' to the competition platform.")

if __name__ == "__main__":
    main()
