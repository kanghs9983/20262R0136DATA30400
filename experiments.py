"""Run the three required comparisons and collect measured local results."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def summarize(root):
    rows = []
    for method in ("bm25", "dense", "ltr"):
        path = root / "outputs" / f"validate_{method}_metrics.json"
        if path.exists():
            metrics = json.loads(path.read_text(encoding="utf-8"))
            rows.append([method, metrics["recall_at_10"], metrics["hits"],
                metrics["target_size"], metrics["seconds"], ""])
    for out in (root / "outputs" / "experiment_summary.csv", root / "experiment_results.csv"):
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "local_recall_at_10", "hits", "validation_size", "seconds", "kaggle_recall_at_10"])
            writer.writerows(rows)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["validate", "predict", "both", "summary"], default="validate")
    parser.add_argument("--student-id")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.action != "summary":
        actions = ("validate", "predict") if args.action == "both" else (args.action,)
        for action in actions:
            for method in ("bm25", "dense", "ltr"):
                out = root / "outputs" if action == "validate" else root / "outputs" / method
                cmd = [sys.executable, str(root / "main.py"), action, "--method", method, "--out", str(out)]
                if args.student_id:
                    cmd += ["--student-id", args.student_id]
                subprocess.run(cmd, check=True, cwd=root)
                if action == "predict":
                    from check_submission import check
                    name = f"{args.student_id}_final.csv" if args.student_id else f"predictions_{method}.csv"
                    check(out / name, root / "data")
    summarize(root)
