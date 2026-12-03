"""Build the private transfer ZIP for the course SageMaker Notebook instance."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package():
    root = Path(__file__).resolve().parents[1]
    files = ["contextual.py", "main.py", "neural.py", "score_graph.py", "hybrid.py",
        "data/catalog.json", "data/train_gold.json", "data/test_queries.json", "data/category_taxonomy.txt"]
    notebook = root / "sagemaker" / "DATA304_L4.ipynb"
    destination = root / "outputs" / "aws" / "DATA304_SageMaker.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for name in files:
            bundle.write(root / name, f"DATA304_L4/{name}")
        bundle.write(notebook, "DATA304_L4/DATA304_L4.ipynb")
    with ZipFile(temporary) as bundle:
        failed = bundle.testzip()
        if failed:
            raise ValueError(f"Archive verification failed for {failed}")
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    package()
