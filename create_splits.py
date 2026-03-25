import pandas as pd
import os
import argparse
from sklearn.model_selection import train_test_split

def create_splits():
    parser = argparse.ArgumentParser(description="Create train/validation splits from train_labels.csv")
    parser.add_argument("--data-root", default="data/DB_extracted", help="Path to data root containing train_labels.csv")
    parser.add_argument("--train-file", default="train_labels.csv", help="Name of the training labels file")
    parser.add_argument("--split-ratio", type=float, default=0.8, help="Ratio of training data (default: 0.8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # input_path = os.path.join(args.data_root, args.train_file)
    # input_path = os.path.abspath(input_path) # Resolve to absolute path for clarity
    
    # Try multiple path combinations to be robust
    candidates = [
        os.path.join(args.data_root, args.train_file),
        os.path.abspath(os.path.join(args.data_root, args.train_file)),
        "/data/lyp/data/DB_extracted/train_labels.csv", # Hardcoded fallback based on user screenshot
        "data/DB_extracted/train_labels.csv",
    ]
    
    input_path = None
    for c in candidates:
        if os.path.exists(c):
            input_path = c
            break
            
    if input_path is None:
        print("Error: train_labels.csv not found in any of the following locations:")
        for c in candidates:
            print(f" - {c}")
        return

    print(f"Reading {input_path}...")
    df = pd.read_csv(input_path)
    
    # Get unique person_ids
    unique_pids = df['person_id'].unique()
    print(f"Found {len(unique_pids)} unique identities.")
    
    # Split identities
    train_pids, valid_pids = train_test_split(unique_pids, train_size=args.split_ratio, random_state=args.seed, shuffle=True)
    
    print(f"Splitting: {len(train_pids)} IDs for training, {len(valid_pids)} IDs for validation.")
    
    # Filter dataframe
    train_df = df[df['person_id'].isin(train_pids)]
    valid_df = df[df['person_id'].isin(valid_pids)]
    
    # Determine output directory based on input_path
    output_dir = os.path.dirname(input_path)
    
    # Save splits
    train_output = os.path.join(output_dir, "train_split.csv")
    valid_output = os.path.join(output_dir, "valid_split.csv")
    
    train_df.to_csv(train_output, index=False)
    valid_df.to_csv(valid_output, index=False)
    
    print(f"Saved training split to {train_output} ({len(train_df)} samples)")
    print(f"Saved validation split to {valid_output} ({len(valid_df)} samples)")

if __name__ == "__main__":
    create_splits()
