import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

from eval_score import load_meta, filter_and_rerank, compute_metrics, SCENARIOS


def load_rankings_map(path: str) -> Tuple[Dict[Tuple[str, str], float], Dict[str, str], Dict[str, str]]:
    scores: Dict[Tuple[str, str], float] = {}
    queries: Dict[str, str] = {}
    galleries: Dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row["query_gallery_id"])
            gid = str(row["gallery_id"])
            scores[(qid, gid)] = float(row["distance"])
            if qid not in queries:
                queries[qid] = row["query_path"]
            if gid not in galleries:
                galleries[gid] = row["gallery_path"]
    return scores, queries, galleries


def fuse_rankings(
    rgb: Dict[Tuple[str, str], float],
    depth: Dict[Tuple[str, str], float],
    weight: float,
) -> Dict[Tuple[str, str], float]:
    fused: Dict[Tuple[str, str], float] = {}
    keys = set(rgb.keys()) & set(depth.keys())
    for key in keys:
        fused[key] = weight * rgb[key] + (1.0 - weight) * depth[key]
    return fused


def to_rows(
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
        for rank, (gid, dist) in enumerate(items, start=1):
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
    rows.sort(key=lambda r: (r["query_gallery_id"], r["rank"]))
    return rows


def evaluate(rows: List[Dict[str, str]], meta: Dict[str, Dict[str, str]]) -> Tuple[float, Dict[str, float]]:
    scenario_scores: Dict[str, float] = {}
    for scenario in SCENARIOS:
        filtered = filter_and_rerank(rows, meta, scenario)
        _, map_score, _ = compute_metrics(filtered, meta, [1, 5, 10])
        scenario_scores[scenario] = map_score
    avg_map = sum(scenario_scores.values()) / len(scenario_scores)
    return avg_map, scenario_scores


def parse_weights(raw: str) -> List[float]:
    weights = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        weights.append(float(item))
    return weights


def main():
    parser = argparse.ArgumentParser(description="Sweep RGB/Depth fusion weights for Cross rankings")
    parser.add_argument("--rgb", required=True, help="RGB rankings CSV")
    parser.add_argument("--depth", required=True, help="Depth rankings CSV")
    parser.add_argument("--weights", default="0.5,0.6,0.7,0.8", help="Comma-separated RGB weights")
    parser.add_argument("--labels-csv", required=True, help="Validation labels CSV for scoring")
    parser.add_argument("--output-dir", default="outputs_val/fusion_sweep", help="Output directory for fused CSVs")
    args = parser.parse_args()

    weights = parse_weights(args.weights)
    rgb, queries, galleries = load_rankings_map(args.rgb)
    depth, _, _ = load_rankings_map(args.depth)
    meta = load_meta(args.labels_csv)

    os.makedirs(args.output_dir, exist_ok=True)
    summary: List[Dict[str, str]] = []

    for w in weights:
        fused = fuse_rankings(rgb, depth, w)
        rows = to_rows(fused, queries, galleries)
        out_path = os.path.join(args.output_dir, f"rankings_cross_w{w:.2f}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["query_gallery_id", "query_path", "gallery_id", "gallery_path", "rank", "distance"],
            )
            writer.writeheader()
            writer.writerows(rows)

        avg_map, scenario_scores = evaluate(rows, meta)
        row = {"weight": f"{w:.2f}", "avg_mAP": f"{avg_map:.4f}", "output": out_path}
        for scenario, score in scenario_scores.items():
            row[scenario] = f"{score:.4f}"
        summary.append(row)
        print(f"w={w:.2f} avg_mAP={avg_map:.4f}")

    summary_path = os.path.join(args.output_dir, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        fieldnames = ["weight", "avg_mAP", *SCENARIOS, "output"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    best = max(summary, key=lambda r: float(r["avg_mAP"]))
    print(f"Best weight: {best['weight']} avg_mAP={best['avg_mAP']}")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
