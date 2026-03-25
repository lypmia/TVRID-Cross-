import argparse
import csv
from collections import defaultdict
from typing import Dict, List, Tuple


def load_rankings(
    path: str,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str], Dict[str, str]]:
    data: Dict[str, Dict[str, float]] = defaultdict(dict)
    queries: Dict[str, str] = {}
    galleries: Dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row["query_gallery_id"])
            gid = str(row["gallery_id"])
            data[qid][gid] = float(row["distance"])
            if qid not in queries:
                queries[qid] = row.get("query_path", "")
            if gid not in galleries:
                galleries[gid] = row.get("gallery_path", "")
    return data, queries, galleries


def normalize_series(values: List[float]) -> List[float]:
    if not values:
        return []
    min_v = min(values)
    max_v = max(values)
    denom = max_v - min_v
    if denom <= 1e-12:
        return [0.0 for _ in values]
    return [(v - min_v) / denom for v in values]


def softmax(values: List[float], temperature: float) -> List[float]:
    if not values:
        return []
    import math
    exps = [math.exp(v / max(temperature, 1e-6)) for v in values]
    s = sum(exps)
    if s <= 1e-12:
        return [0.0 for _ in values]
    return [e / s for e in exps]


def ranks_from_values(values: List[float]) -> List[int]:
    idx = list(range(len(values)))
    idx.sort(key=lambda i: values[i])
    ranks = [0] * len(values)
    r = 1
    for i in idx:
        ranks[i] = r
        r += 1
    return ranks


def build_fused(
    rgb: Dict[str, Dict[str, float]],
    depth: Dict[str, Dict[str, float]],
    w: float,
) -> Dict[str, Dict[str, float]]:
    fused: Dict[str, Dict[str, float]] = defaultdict(dict)
    for qid in set(rgb.keys()) & set(depth.keys()):
        rgb_items = rgb[qid]
        depth_items = depth[qid]
        common_gids = sorted(set(rgb_items.keys()) & set(depth_items.keys()))
        if not common_gids:
            continue
        rgb_vals = [rgb_items[gid] for gid in common_gids]
        depth_vals = [depth_items[gid] for gid in common_gids]
        rgb_norm = normalize_series(rgb_vals)
        depth_norm = normalize_series(depth_vals)
        for gid, r, d in zip(common_gids, rgb_norm, depth_norm):
            fused[qid][gid] = w * r + (1 - w) * d
    return fused


def build_fused_softmax(
    rgb: Dict[str, Dict[str, float]],
    depth: Dict[str, Dict[str, float]],
    w: float,
    temperature: float,
) -> Dict[str, Dict[str, float]]:
    fused: Dict[str, Dict[str, float]] = defaultdict(dict)
    for qid in set(rgb.keys()) & set(depth.keys()):
        rgb_items = rgb[qid]
        depth_items = depth[qid]
        common_gids = sorted(set(rgb_items.keys()) & set(depth_items.keys()))
        if not common_gids:
            continue
        rgb_vals = [rgb_items[gid] for gid in common_gids]
        depth_vals = [depth_items[gid] for gid in common_gids]
        rgb_norm = normalize_series(rgb_vals)
        depth_norm = normalize_series(depth_vals)
        rgb_scores = softmax([-v for v in rgb_norm], temperature)
        depth_scores = softmax([-v for v in depth_norm], temperature)
        for i, gid in enumerate(common_gids):
            s = w * rgb_scores[i] + (1 - w) * depth_scores[i]
            fused[qid][gid] = -s
    return fused


def build_fused_rrf(
    rgb: Dict[str, Dict[str, float]],
    depth: Dict[str, Dict[str, float]],
    w: float,
    k: int,
    dynamic_beta: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    fused: Dict[str, Dict[str, float]] = defaultdict(dict)
    for qid in set(rgb.keys()) & set(depth.keys()):
        rgb_items = rgb[qid]
        depth_items = depth[qid]
        common_gids = sorted(set(rgb_items.keys()) & set(depth_items.keys()))
        if not common_gids:
            continue
        rgb_vals = [rgb_items[gid] for gid in common_gids]
        depth_vals = [depth_items[gid] for gid in common_gids]
        rgb_norm = normalize_series(rgb_vals)
        depth_norm = normalize_series(depth_vals)
        rgb_ranks = ranks_from_values(rgb_norm)
        depth_ranks = ranks_from_values(depth_norm)
        w_local = w
        if dynamic_beta > 0 and len(rgb_norm) >= 2:
            mr = sorted(rgb_norm)[1] - sorted(rgb_norm)[0]
            md = sorted(depth_norm)[1] - sorted(depth_norm)[0]
            w_local = max(0.0, min(1.0, w + dynamic_beta * (mr - md)))
        for i, gid in enumerate(common_gids):
            sr = 1.0 / (k + rgb_ranks[i])
            sd = 1.0 / (k + depth_ranks[i])
            s = w_local * sr + (1.0 - w_local) * sd
            fused[qid][gid] = -s
    return fused


def rank_rows(
    fused: Dict[str, Dict[str, float]],
    queries: Dict[str, str],
    galleries: Dict[str, str],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for qid, items in fused.items():
        sorted_items = sorted(items.items(), key=lambda x: x[1])
        for rank, (gid, dist) in enumerate(sorted_items, start=1):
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
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fuse RGB and Depth rankings into Cross rankings (pro)")
    parser.add_argument("--rgb", required=True, help="RGB rankings CSV")
    parser.add_argument("--depth", required=True, help="Depth rankings CSV")
    parser.add_argument("--weight", type=float, default=0.7, help="RGB weight")
    parser.add_argument("--w_rgb", type=float, default=None, help="RGB weight")
    parser.add_argument("--method", choices=["score", "softmax", "rrf"], default="score", help="Fusion method")
    parser.add_argument("--softmax-temp", type=float, default=0.2, help="Softmax temperature")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF k")
    parser.add_argument("--dynamic-beta", type=float, default=0.0, help="Dynamic weight beta")
    parser.add_argument("--output", required=True, help="Output Cross rankings CSV")
    args = parser.parse_args()

    weight = args.weight if args.weight is not None else 0.7
    if args.w_rgb is not None:
        weight = args.w_rgb

    rgb, rgb_queries, rgb_galleries = load_rankings(args.rgb)
    depth, depth_queries, depth_galleries = load_rankings(args.depth)

    queries = dict(depth_queries)
    queries.update(rgb_queries)
    galleries = dict(depth_galleries)
    galleries.update(rgb_galleries)

    if args.method == "score":
        fused = build_fused(rgb, depth, weight)
    elif args.method == "softmax":
        fused = build_fused_softmax(rgb, depth, weight, args.softmax_temp)
    else:
        fused = build_fused_rrf(rgb, depth, weight, args.rrf_k, args.dynamic_beta)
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
