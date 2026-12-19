# DATA304 · Which Product Are These Reviews About?

Retrieve ten distinct product IDs for each bundle of five reviews in a
50,000-product catalog. This is the clean course submission checkout for
`20262R0136DATA30400`.

| Method | Local R@10 (Main) | Local R@10 (Alternate) | Kaggle Public R@10 |
|---|---:|---:|---:|
| BM25 | 0.18750 | N/A | N/A |
| Catalog-only neural dense retrieval | 0.02275 | N/A | N/A |
| Dense retrieval with end-to-end listwise fine-tuning | 0.40150 | N/A | N/A |
| v649 protected origin | 0.86800 | 0.85900 | 0.85748 |
| v649 leaf384 mean | 0.86800 | 0.86050 | 0.85970 |

Baseline scores use seed 42 and a product-group split (16,000 train, 4,000
validation) with the complete catalog. The three Kaggle baseline scores have
no receipts in the available evidence. Both final validation routes use
the same 4,000 products under different reference conditions. Public scores
are user-reported and linked to an original saved submission. Private score and
selection are unverified.

## Setup

Use Python 3.13. Install the pinned `requirements.txt` in a virtual
environment. On a CPU-only Windows machine install PyTorch 2.9.1 from the
PyTorch CPU wheel index first. Put the four course-provided files
`catalog.json`, `train_gold.json`, `test_queries.json`, and
`category_taxonomy.txt` under `data/` or pass `--data`.

```bash
python -m pip install -r requirements.txt
python -B -m unittest test_predict_mean test_pipeline -q
bash run.sh baselines
bash run.sh baseline-csv ltr
```

BM25, dense, and LTR are runnable directly with
`python main.py validate --method bm25` (also `dense`, `ltr`).
The dense model uses a trainable embedding table initialized with a
96-dimensional decomposition of catalog TF-IDF. LTR fine-tunes the same
encoder with a listwise objective, in-batch positives, and BM25 hard
negatives. The baseline predictor writes the required student-ID filename.

## Reproduce the best official CSV from the archived inference boundary

```bash
bash run.sh final
python check_submission.py outputs/final/2024320335_final.csv
```

On Windows, use `python predict_mean.py` if Bash is
unavailable. This runs the exact final protected-slot selector from stored
v649 prior/score evidence and the two E5-large v1 heads. It verifies both
data files and the output digest. The verified CSV contains all 19,858
queries with ten distinct products each in original query order. SHA-256
`b14ba994505f12e7b8a55530f53a43a5f668803057ea9f3fce0d4c7e0cb055f1`.

The default [official_mean.npz](assets/official_mean.npz) is included in this repository.
Use the original course files `catalog.json` and `test_queries.json` in `data/`
or supply their folder using `--data`. Replay needs Python 3.13 and NumPy.
The archive contains catalog row indices, candidate scores, eligibility masks,
slot counts, and input file hashes. Its SHA-256 is
`563bfc572ed4f486df67a3ca8b1531aeef2da52041927cc11ccf105093b29251`.
Use `--archive PATH` to select another copy. End-to-end retraining still
requires the historical prior and E5 training artifacts described in
[the reproduction notes](report_materials/12_REPRODUCIBILITY.md).

## Research evidence

`report_materials/` documents the candidate union, stage-wise ablation,
evaluation split, official Public and local results, and input policy. The
release includes aggregate evidence and the single score archive used by
the final selector. Raw reviews, case identifiers and training checkpoints
stay in the original workspace.

Report template: [ACM Small Standard Format](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw).
