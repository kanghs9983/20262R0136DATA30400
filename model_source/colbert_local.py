"""Pinned MS MARCO ColBERTv2.0. Download public model files only, no remote inference.
https://huggingface.co/colbert-ir/colbertv2.0
https://arxiv.org/abs/2112.01488
"""
from pathlib import Path
import hashlib
import requests

REV="c1e84128e85ef755c096a95bdb06b47793b13acf"
SHA="3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"
ROOT=Path("cache/colbert")/REV
OUT=Path("outputs/v236_colbert")


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def checkpoint():
    ROOT.mkdir(exist_ok=True,parents=True)
    for name in ("config.json","vocab.txt","artifact.metadata","model.safetensors"):
        dest=ROOT/name
        if not dest.is_file():
            url=f"https://huggingface.co/colbert-ir/colbertv2.0/resolve/{REV}/{name}"
            with requests.get(url,stream=True,timeout=(12,90)) as response:
                if not response.ok:
                    raise RuntimeError(f"{name}: download returned {response.status_code}")
                with dest.with_suffix(".part").open("wb") as f:
                    for block in response.iter_content(chunk_size=1024**2):
                        f.write(block)
            if name=="model.safetensors":
                assert digest(dest.with_suffix(".part"))==SHA
            dest.with_suffix(".part").replace(dest)
        print(name,dest.stat().st_size,flush=True)
    assert digest(ROOT/"model.safetensors")==SHA
    assert digest(ROOT/"vocab.txt")==digest(Path("cache/v214/e5-small/vocab.txt"))


if __name__=="__main__":
    checkpoint()
