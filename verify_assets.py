"""Check byte length and SHA-256 for all public artifacts, optionally private files."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(private=False):
    count = 0
    with (ROOT / "assets/manifest.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["distribution"] == "private" and not private:
                continue
            path = ROOT / row["file"]
            if path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"Wrong size for {row['file']}")
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Wrong digest for {row['file']}")
            count += 1
    print("PASS artifact sizes and SHA-256:", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help="Also check cache/mean_*.npz")
    verify(parser.parse_args().private)
