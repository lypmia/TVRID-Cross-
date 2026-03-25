#!/usr/bin/env python3
"""
修复提交用 CSV：路径反斜杠 → 正斜杠，ID 补全为 4 位字符串。
针对 outputs_val/ 目录下的 rankings_rgb.csv / rankings_depth.csv / rankings_cross.csv
"""

import argparse
import os
import pandas as pd

FILES = ["rankings_rgb.csv", "rankings_depth.csv", "rankings_cross.csv"]
DEFAULT_DIR = "/data/lyp/compation/ICPR-2026-TVRID-main/outputs_val"


def fix_csv(filepath: str) -> None:
    if not os.path.exists(filepath):
        print(f"⚠️ 找不到文件: {filepath}，跳过。")
        return

    filename = os.path.basename(filepath)
    print(f"正在修复 {filename} ...")
    try:
        df = pd.read_csv(filepath)

        # 1. 路径：Windows \ → Linux /
        if "query_path" in df.columns:
            df["query_path"] = df["query_path"].astype(str).str.replace("\\", "/", regex=False)
        if "gallery_path" in df.columns:
            df["gallery_path"] = df["gallery_path"].astype(str).str.replace("\\", "/", regex=False)

        # 2. ID 转为字符串并补全为 4 位数字 (例如 20 -> 0020)
        # 这是解决 Development Phase 0 分的关键
        if "query_gallery_id" in df.columns:
            df["query_gallery_id"] = df["query_gallery_id"].astype(str).str.zfill(4)
        if "gallery_id" in df.columns:
            df["gallery_id"] = df["gallery_id"].astype(str).str.zfill(4)

        df.to_csv(filepath, index=False)
        print(f"✅ {filename} 修复完成！(路径已改为 /，ID 已补全为 4 位)")

    except Exception as e:
        print(f"❌ 处理 {filename} 时出错: {e}")


def main():
    parser = argparse.ArgumentParser(description="修复提交 CSV（路径与 ID 格式）")
    parser.add_argument(
        "--dir",
        default=DEFAULT_DIR,
        help=f"存放 CSV 的目录，默认: {DEFAULT_DIR}",
    )
    args = parser.parse_args()

    base = os.path.abspath(args.dir)
    print(f"目标目录: {base}\n")

    for f in FILES:
        fix_csv(os.path.join(base, f))

    print("\n🎉 所有文件处理完毕！请将这三个文件重新打包 zip 提交。")


if __name__ == "__main__":
    main()