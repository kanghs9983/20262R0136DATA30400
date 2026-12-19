"""Validate the complete official submission schema and catalog membership."""
import argparse
import csv
import json
from pathlib import Path


def recorded_submission(version):
    """Find the frozen submission record for a pipeline's anchor version."""
    config = json.loads(Path("outputs/best_config.json").read_text(encoding="utf-8"))
    while config and config.get("version")!=version:
        config = config.get("previous_best")
    if not config:
        raise ValueError(f"Missing archived submission configuration for {version}")
    return config


def check(path, data):
    catalog = json.loads((data / "catalog.json").read_text(encoding="utf-8-sig"))
    tests = json.loads((data / "test_queries.json").read_text(encoding="utf-8-sig"))
    valid = {str(r["item_id"]) for r in catalog}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]:
            raise ValueError("Wrong submission header")
        rows = list(reader)
    if len(rows) != len(tests):
        raise ValueError(f"Expected {len(tests)} rows, got {len(rows)}")
    for i, (row, query) in enumerate(zip(rows, tests), 2):
        if len(row) != 11 or row[0] != str(query["query_id"]):
            raise ValueError(f"Wrong columns or query order at CSV row {i}")
        if len(set(row[1:])) != 10 or not set(row[1:]) <= valid:
            raise ValueError(f"Invalid or duplicate product IDs at CSV row {i}")
    print(f"PASS {path}: {len(rows)} rows, 11 columns, unique valid top-10 IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    check(args.csv, args.data)
