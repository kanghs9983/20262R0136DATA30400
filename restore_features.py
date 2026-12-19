"""Restore optional Leaf384 embeddings locally with the course-provided training file."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/kanghs9983/20262R0136DATA30400/releases/download/leaf384-features/"
CHUNK = 96 * 1024 * 1024


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def restore(args):
    raw = (args.data / "train_gold.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c":
        raise ValueError("Expected the unmodified course train_gold.json")
    key = hashlib.sha256(b"DATA304-Leaf384-features-v1\x00" + raw).digest()
    del raw
    cipher = AESGCM(key)
    with (ROOT / "assets/manifest.csv").open(encoding="utf-8", newline="") as f:
        entries = [r for r in csv.DictReader(f) if r["distribution"] == "private"]
    args.out.mkdir(parents=True, exist_ok=True)
    for row in entries:
        dst = args.out / Path(row["file"]).name
        if dst.exists():
            if sha(dst) != row["sha256"]:
                raise FileExistsError(f"Refusing to overwrite {dst}")
            print("Already verified", dst.name)
            continue
        size = int(row["bytes"])
        with TemporaryDirectory(dir=args.out) as tmp:
            stage = Path(tmp) / dst.name
            with stage.open("xb") as stream:
                for i, start in enumerate(range(0, size, CHUNK)):
                    name = f"{dst.name}.{i:02d}.aes"
                    expected = min(CHUNK, size - start) + 28
                    if args.parts:
                        payload = (args.parts / name).read_bytes()
                    else:
                        with urlopen(URL + name, timeout=180) as response:
                            payload = response.read(expected + 1)
                    if len(payload) != expected:
                        raise ValueError("Incomplete asset: " + name)
                    stream.write(cipher.decrypt(payload[:12], payload[12:], name.encode()))
                    print("Authenticated", name, flush=True)
            if sha(stage) != row["sha256"]:
                raise ValueError("Feature fingerprint mismatch")
            stage.rename(dst)
        print("Verified", dst.name, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "cache")
    parser.add_argument("--parts", type=Path, help="Local directory containing downloaded .aes parts")
    restore(parser.parse_args())
