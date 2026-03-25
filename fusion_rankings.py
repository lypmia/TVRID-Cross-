import argparse
import csv
from collections import defaultdict
from typing import Dict, List, Tuple


def load_rankings(path: str) -> Dict[Tuple[str, str], float]:
    data: Dict[Tuple[str, str], float] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row["query_gallery_id"])
            gid = str(row["gallery_id"])
            data[(qid, gid)] = float(row["distance"])
    return data


def load_queries(path: str) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row["query_gallery_id"])
            queries[qid] = row["query_path"]
    return queries


def load_galleries(path: str) -> Dict[str, str]:
    galleries: Dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = str(row["gallery_id"])
            if gid not in galleries:
                galleries[gid] = row["gallery_path"]
    return galleries


def build_fused(
    rgb: Dict[Tuple[str, str], float],
    depth: Dict[Tuple[str, str], float],
    w: float,
) -> Dict[Tuple[str, str], float]:
    fused: Dict[Tuple[str, str], float] = {}
    keys = set(rgb.keys()) & set(depth.keys())
    for key in keys:
        fused[key] = w * rgb[key] + (1 - w) * depth[key]
    return fused


def rank_rows(
    fused: Dict[Tuple[str, str], float],
    queries: Dict[str, str],
    galleries: Dict[str, str],
) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for (qid, gid), dist in fused.items():
        grouped[qid].append((gid, dist))

    rows: List[Dict[str, str]] = []
    for qid, items in grouped.items():
        items.sort(key=lambda x: x[1])
        rank = 1
        for gid, dist in items:
            rows.append(
                {
                    "query_gallery_id": qid,
                    "query_path": queries.get(qid, ""),
                    "gallery_id": gid,
                    "gallery_path": galleries.get(gid, ""),
                    "rank": rank,
                    "distance": dist,
                }
            )
            rank += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fuse RGB and Depth rankings into Cross rankings")
    parser.add_argument("--rgb", required=True, help="RGB rankings CSV")
    parser.add_argument("--depth", required=True, help="Depth rankings CSV")
    parser.add_argument("--weight", type=float, default=0.7, help="RGB weight")
    parser.add_argument("--output", required=True, help="Output Cross rankings CSV")
    args = parser.parse_args()

    rgb = load_rankings(args.rgb)
    depth = load_rankings(args.depth)
    queries = load_queries(args.rgb)
    galleries = load_galleries(args.rgb)

    fused = build_fused(rgb, depth, args.weight)
    rows = rank_rows(fused, queries, galleries)

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_gallery_id", "query_path", "gallery_id", "gallery_path", "rank", "distance"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
