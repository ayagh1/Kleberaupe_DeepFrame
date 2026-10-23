"""
collect_results.py
--------------------
Scans your output/ folder for every *_summary.json file produced by
train.py, evaluate_extra.py, and post_process.py, and consolidates them
into one clean master table -- so results from every experiment are in
one place instead of scattered across terminal scrollback.

Run this anytime, as often as you like -- it just re-scans and rebuilds
the table fresh each time, so it always reflects everything you've run
so far.

Usage:
    python collect_results.py --output_dir output --out results_master.csv

Outputs:
    results_master.csv - one row per experiment, every metric as a column
    results_master.md   - same data as a readable Markdown table
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def collect(output_dir: Path) -> pd.DataFrame:
    rows = []

    for run_dir in sorted(output_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        row = {"run": run_dir.name}

        bench_path = run_dir / "benchmark_summary.json"
        if bench_path.exists():
            bench = load_json(bench_path)
            row.update({
                "model": bench.get("model"),
                "encoder": bench.get("encoder"),
                "real_boost": bench.get("real_boost"),
                "params_M": bench.get("params_millions"),
                "best_val_iou": bench.get("best_val_iou"),
                "blended_test_iou": bench.get("test_iou"),
                "inference_ms": bench.get("inference_latency_ms_per_image"),
            })

        extra_path = run_dir / "extra_eval_summary.json"
        if extra_path.exists():
            extra = load_json(extra_path)
            t05 = extra.get("threshold_0.5", {})
            row["real_iou_thresh0.5"] = t05.get("by_source", {}).get("real")
            row["synthetic_iou_thresh0.5"] = t05.get("by_source", {}).get("synthetic")
            row["best_threshold"] = extra.get("best_threshold")
            tuned_key = f"threshold_{extra.get('best_threshold')}"
            tuned = extra.get(tuned_key, {})
            row["real_iou_tuned_threshold"] = tuned.get("by_source", {}).get("real")
            row["synthetic_iou_tuned_threshold"] = tuned.get("by_source", {}).get("synthetic")

        post_path = run_dir / "post_process_summary.json"
        if post_path.exists():
            post = load_json(post_path)
            row["real_iou_before_postprocess"] = post.get("by_source_before", {}).get("real")
            row["real_iou_after_postprocess"] = post.get("by_source_after", {}).get("real")

        if len(row) > 1:  # only keep runs that had at least one summary file
            rows.append(row)

    return pd.DataFrame(rows)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Builds a Markdown table manually, avoiding the optional 'tabulate'
    dependency that pandas' built-in to_markdown() requires."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--out", type=str, default="results_master.csv")
    args = parser.parse_args()

    df = collect(args.output_dir)
    if df.empty:
        print(f"No summary files found under {args.output_dir}")
        return

    csv_path = Path(args.out)
    df.to_csv(csv_path, index=False)

    md_path = csv_path.with_suffix(".md")
    with open(md_path, "w") as f:
        f.write(f"# Results — {len(df)} experiments\n\n")
        f.write(df_to_markdown(df))

    print(f"Wrote {csv_path} and {md_path}")
    print(f"\n{len(df)} experiments found:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()