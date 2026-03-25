import argparse
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

REQUIRED_FILES = ("rankings_rgb.csv", "rankings_depth.csv", "rankings_cross.csv")
REQUIRED_COLUMNS = [
    "query_gallery_id",
    "query_path",
    "gallery_id",
    "gallery_path",
    "rank",
    "distance",
]


def check_zip_structure(zip_path: Path):
    errors = []
    warnings = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        root_files = {n for n in names if "/" not in n and "\\" not in n}
        nested = [n for n in names if "/" in n or "\\" in n]
        missing = [f for f in REQUIRED_FILES if f not in root_files]
        if missing:
            errors.append(f"ZIP 根目录缺少文件: {missing}")
        if nested:
            warnings.append(f"检测到非根目录文件: {nested[:5]}")
        extras = sorted(root_files - set(REQUIRED_FILES))
        if extras:
            warnings.append(f"ZIP 根目录存在额外文件: {extras}")
    return errors, warnings


def validate_single_csv(path: Path, name: str):
    errors = []
    warnings = []
    stats = {}

    if not path.exists():
        errors.append(f"文件不存在: {path}")
        return errors, warnings, stats

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        errors.append(f"读取失败: {exc}")
        return errors, warnings, stats

    if df.empty:
        errors.append("CSV 为空")
        return errors, warnings, stats

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        errors.append(f"缺少列: {missing_columns}")
        return errors, warnings, stats

    if list(df.columns) != REQUIRED_COLUMNS:
        warnings.append(f"列顺序与推荐不一致，当前顺序: {list(df.columns)}")

    df = df[REQUIRED_COLUMNS].copy()

    null_counts = df[REQUIRED_COLUMNS].isna().sum()
    has_null = null_counts[null_counts > 0]
    if not has_null.empty:
        errors.append(f"存在空值: {has_null.to_dict()}")

    rank_numeric = pd.to_numeric(df["rank"], errors="coerce")
    distance_numeric = pd.to_numeric(df["distance"], errors="coerce")
    if rank_numeric.isna().any():
        errors.append("rank 列包含非数值")
    if distance_numeric.isna().any():
        errors.append("distance 列包含非数值")

    if errors:
        return errors, warnings, stats

    df["rank"] = rank_numeric.astype(int)
    df["distance"] = distance_numeric.astype(float)

    if (df["rank"] < 1).any():
        errors.append("存在 rank < 1 的记录")

    duplicated_query_rank = df.duplicated(subset=["query_gallery_id", "rank"]).sum()
    if duplicated_query_rank > 0:
        errors.append(f"存在重复 (query_gallery_id, rank): {duplicated_query_rank} 条")

    bad_rank_queries = []
    for qid, group in df.groupby("query_gallery_id", sort=False):
        ranks = sorted(group["rank"].tolist())
        expected = list(range(1, len(ranks) + 1))
        if ranks != expected:
            bad_rank_queries.append(qid)
    if bad_rank_queries:
        errors.append(f"rank 非连续或不从 1 开始的 query 数量: {len(bad_rank_queries)}")

    same_path = (df["query_path"] == df["gallery_path"]).sum()
    if same_path > 0:
        errors.append(f"检测到 self-match(query_path==gallery_path): {same_path} 条")

    same_id = (df["query_gallery_id"] == df["gallery_id"]).sum()
    if same_id > 0:
        warnings.append(f"检测到 query_gallery_id == gallery_id: {same_id} 条")

    distance_std = float(df["distance"].std(ddof=0))
    if distance_std < 1e-12:
        warnings.append("distance 方差极低，可能退化为常数")

    stats = {
        "rows": int(len(df)),
        "queries": int(df["query_gallery_id"].nunique()),
        "min_rank": int(df["rank"].min()),
        "max_rank": int(df["rank"].max()),
        "distance_min": float(df["distance"].min()),
        "distance_max": float(df["distance"].max()),
        "distance_mean": float(df["distance"].mean()),
        "distance_std": distance_std,
    }
    return errors, warnings, stats


def run_validation(base_dir: Path):
    overall_errors = 0
    print(f"====== 提交验证报告（目录: {base_dir}）======\n")
    for track, filename in (
        ("RGB", "rankings_rgb.csv"),
        ("Depth", "rankings_depth.csv"),
        ("Cross", "rankings_cross.csv"),
    ):
        print(f"[{track}] {filename}")
        errors, warnings, stats = validate_single_csv(base_dir / filename, track)
        for message in errors:
            print(f"❌ {message}")
        for message in warnings:
            print(f"⚠️ {message}")
        if stats:
            print(
                "✅ rows={rows}, queries={queries}, rank=[{min_rank},{max_rank}], "
                "distance(min/mean/max/std)=({distance_min:.6f}/{distance_mean:.6f}/{distance_max:.6f}/{distance_std:.6f})".format(
                    **stats
                )
            )
        if not errors and not warnings and stats:
            print("✅ 通过全部检查")
        if errors:
            overall_errors += len(errors)
        print("-" * 60)

    print("====== 验证结束 ======")
    if overall_errors > 0:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="验证 TVRID 提交文件（目录或 zip）")
    parser.add_argument("--dir", default=None, help="包含 3 个 rankings_*.csv 的目录")
    parser.add_argument("--zip", default=None, help="submission.zip 路径")
    args = parser.parse_args()

    if bool(args.dir) == bool(args.zip):
        raise SystemExit("请且仅提供 --dir 或 --zip 其中一个参数")

    if args.zip:
        zip_path = Path(args.zip)
        if not zip_path.exists():
            raise SystemExit(f"ZIP 文件不存在: {zip_path}")
        errors, warnings = check_zip_structure(zip_path)
        print(f"====== ZIP 结构检查（{zip_path}）======")
        for message in errors:
            print(f"❌ {message}")
        for message in warnings:
            print(f"⚠️ {message}")
        if errors:
            raise SystemExit(1)
        print("✅ ZIP 结构检查通过\n")
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmpdir)
            run_validation(Path(tmpdir))
    else:
        run_validation(Path(args.dir))


if __name__ == "__main__":
    main()
