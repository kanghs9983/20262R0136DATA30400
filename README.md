# DATA304 · Which Product Are These Reviews About?

**2026 Fall** · **v649_leaf384_mean** · **Kaggle Public Recall@10 0.85970** (author-reported)

## Quick start for grading

Use Python 3.13, Bash and an unmodified copy of the two official JSON files. Run from the repository root. No GPU, remote service, private cache, external model or Git LFS is needed for the official CSV.

```bash
git clone https://github.com/kanghs9983/20262R0136DATA30400.git
cd 20262R0136DATA30400
python -m venv .venv
source .venv/bin/activate  # Git Bash on Windows: source .venv/Scripts/activate
python -m pip install numpy==2.4.2
# Place catalog.json and test_queries.json under data/ before continuing.
bash run.sh final
python check_submission.py outputs/final/2024320335_final.csv
bash run.sh verify
```

**Expected output** · `outputs/final/2024320335_final.csv` · 19,858 rows · 10 unique catalog IDs per query

```text
CSV SHA-256  b14ba994505f12e7b8a55530f53a43a5f668803057ea9f3fce0d4c7e0cb055f1
NPZ SHA-256  563bfc572ed4f486df67a3ca8b1531aeef2da52041927cc11ccf105093b29251
```

### Recompute earlier stages on CPU

For a single check of the shipped artifacts, ranker training, earlier scoring and both submission digests, install SciPy 1.17.0 alongside NumPy and run **`bash run.sh grade`**. To check only the downloadable files, use `python verify_assets.py`. Two anonymous decision traces are in the [case study](report_materials/09_CASE_STUDY_GUIDE.md).

This second route works from the same clone and official inputs. It does **not** use `official_mean.npz` for prediction.

```bash
python -m pip install scipy==1.17.0
bash run.sh train
python candidate_ranker.py
python score_v649.py
bash run.sh inference --upstream
bash run.sh verify --csv outputs/inference/2024320335_final.csv
```

| Command | Starting point | What is recomputed |
|---|---|---|
| `final` | Archived menus, prices and correction | Protected top ten, ID conversion and CSV |
| `inference` | 300 candidates, utilities, two slates and three channel similarities | Ten market rounds, slate protection, menu, dual residuals and selection |
| `inference --upstream` | Four retrieval streams, stored intermediate panels and two slates | Candidate fusion, initial listwise utilities, origin and four-channel correction, then inference |
| `train` | Bundled development design and match mask | Original listwise fit and coefficient comparison |
| `train heads` | Restricted training features | Both buyer heads, separately |
| `encode` | Course text, pinned E5, trained adapters and v649 support | Five buyer vectors per query and two product galleries |
| `verify` | A generated CSV and course inputs | Schema, membership, order, uniqueness and exact CSV/archive digests |

**Scope.** These are validated entry points at different stages of a historical training pipeline. They do not rebuild every upstream model from raw data. The first listwise utilities are recomputed for comparison. Later trained panels are restored at a verified candidate order. The two incoming slates and several learned scores are also archived. Training a new ranker does not silently replace the official fitted parameters.

## 1. Project overview

Given five reviews, find the single underlying product among 50,000 items. Each query receives exactly ten different IDs. A hit anywhere in that set is worth one. The released decisions are tied to the original query cohort because market competition operates across queries.

## 2. Final Kaggle performance

| System | Local Main R@10 | Local Alternate R@10 | Kaggle Public R@10 |
|---|---:|---:|---:|
| BM25 | 0.18750 | — | Unverified |
| Catalog-only dense | 0.02275 | — | Unverified |
| Fine-tuned listwise dense | 0.40150 | — | Unverified |
| v649 protected origin | 0.86800 | 0.85900 | 0.85748 |
| **v649_leaf384_mean** | **0.86800** | **0.86050** | **0.85970** |

Main and Alternate reuse the same 4,000 products under different reference conditions. They are dependent evaluations and have been inspected repeatedly. Baseline scores use a product-group split with 16,000 training and 4,000 validation rows. Public results are reported separately from local measurements. No private score or new Kaggle submission is claimed.

## 3. Method overview

1. **Candidate generation.** Use catalog, reference neural, reference tree and broad rankings. Take 196, 32, 32 and 40 nominations in order, then append remaining catalog rows. Preserve first occurrences until 300 unique products remain. Four channel lists include extra rows for censored-score features.
2. **Ranking.** Build 25 features using score availability, channel floors, transformed scores and reference status. Fit a regularized listwise softmax. Additional learned panels, temporal features and pairwise evidence feed the historical market. See [source trace](model_source/README.md).
3. **Conditional calibration.** Sum the pre-price and origin scores. Combine drift, clock, regime and lexical channels for unindexed candidates. Renormalize their log mass within each query, keeping the reference-backed utilities unchanged.
4. **Joint market.** Calibrate logits, then recompute each item's price from bids of *other* queries in ten fixed rounds. Subtract price from calibrated utility. Preserve reference slots and accept only balanced substitutions from the archived proposed slate.
5. **Leaf384.** Prefer eligible incumbents and admit up to four more unindexed rivals. Reassign the sorted score gaps within the menu. Encode reviews separately. For each of two heads, average the five normalized residual projections, compare to the 384-token gallery, and subtract the original buyer–144-token similarity. Multiply each difference by the stored scale and average the two deltas. Stable selection changes eligible slots only.

## 4. Repository structure

| Location | Purpose |
|---|---|
| [run.sh](run.sh), [predict_mean.py](predict_mean.py), [check_submission.py](check_submission.py) | Official CPU reproduction and validation |
| [candidate_ranker.py](candidate_ranker.py), [fit_listwise.py](fit_listwise.py) | Channel fusion, feature generation, fitting |
| [score_v649.py](score_v649.py), [reproduce.py](reproduce.py) | Upstream scoring, competition and prediction |
| [encode_leaf.py](encode_leaf.py), [train_heads.py](train_heads.py) | Offline E5 forward pass and CPU buyer fitting |
| [assets](assets/) | Portable numerical artifacts and checksums |
| [model_source](model_source/) | Original research modules and [dependency inventory](model_source/imports.csv) |
| [report_materials](report_materials/) | Historical comparisons, limitations and aggregate evidence |
| `data/`, `cache/`, `outputs/` | Local-only inputs, intermediate files and generated results |

## 5. Environment setup

The quick route needs NumPy only. Add SciPy for the listwise fit and upstream utilities. Use **separate** environments for the historical Leaf path and the baseline suite because their PyTorch pins differ. Python 3.11+ is needed for file hashing. Python 3.13 was used for verification.

- Baselines: `python -m pip install -r requirements.txt`.
- Leaf heads and encoder: `python -m pip install -r requirements-leaf.txt`. Install a compatible CUDA build of PyTorch 2.7.1 for text encoding. The verification machine used 2.7.1+cu118.
- On Windows use Git Bash, or call `python predict_mean.py` and `python reproduce.py verify` directly. Set `PYTHON` to select the interpreter used by the shell script.

## 6. Required dataset files

Keep the original competition downloads local. Place `catalog.json` (50,000) and `test_queries.json` (19,858) in `data/`. Add `train_gold.json` (20,000) and `category_taxonomy.txt` (500 paths) for baseline and historical work. Use `--data /path/to/data` on the prediction and verification commands for a different location. Reformatting or reordering JSON will change its fingerprint.

## 7. Quick reproduction of the final submission

Use the commands at the top. `final` reads the bundled [official archive](assets/official_mean.npz), validates input bytes, chooses candidates, and writes the official filename only after matching the digest. Use `--out outputs/another_run` to isolate a replay. `inference` has its own default output directory. No command submits anything to Kaggle.

## 8. Model training and inference

### CPU listwise fit, no private files

`bash run.sh train` fits the released 25 coefficients from a design tensor of shape 1,600 × 300 × 25, with two views of 800 development products. The included mask identifies training positives on their natural slates. Slates without a positive are skipped. L-BFGS-B minimizes summed listwise negative log likelihood plus four times the squared coefficient norm. The command compares the fit with the shipped parameters and saves `outputs/listwise.npz`. The maximum coefficient difference on the original CPU was 0.0.

### Refitting the two buyer heads and predicting from embeddings

First restore the restricted files using the commands in §9. The unmodified packaged weights can be used directly by omitting `--heads`. Each training run needs a new output directory.

```bash
bash run.sh train heads --features cache/mean_train.npz --out outputs/rebuilt_heads
bash run.sh inference --features cache/mean_inference.npz --heads outputs/rebuilt_heads --out outputs/refit
bash run.sh verify --csv outputs/refit/2024320335_final.csv
```

The first head uses 9,599 gold rows. The second adds 4,110 pseudo-pairs. The expansion in [leaf384_new.py](model_source/leaf384_new.py) requires two views to agree at rank one with a positive margin, excludes catalog items with gold labels, filters review duplicates and retains one assignment per new item. It uses provided test **inputs**. No hidden test labels are required. Each head learns a bias-free 1,024 → 64 → 1,024 residual. Training compares each of five review vectors with competing products of the same leaf. AdamW uses learning rate 0.002, weight decay 0.02, gradient norm cap 2 and four epochs. Refit both heads on CPU and check the actual tensor differences. Both were 0.0 on the verification machine.

### Optional text encoding from the two JSON files

Download the original [intfloat/e5-large v1 snapshot](https://huggingface.co/intfloat/e5-large/tree/4dc6d853a804b9c8886ede6dda8a073b7dc08a81) separately. The encoder runs offline and verifies every file against pinned SHA-256 hashes. Do not substitute a v2 checkpoint.

```bash
rev=4dc6d853a804b9c8886ede6dda8a073b7dc08a81
mkdir -p "cache/$rev"
for file in config.json tokenizer.json vocab.txt model.safetensors; do
  curl -fL "https://huggingface.co/intfloat/e5-large/resolve/$rev/$file" -o "cache/$rev/$file"
done
bash run.sh encode --probe
# Optional full re-encoding. The output is private and must stay out of Git.
bash run.sh encode --out cache/reencoded.npz
bash run.sh inference --features cache/reencoded.npz --reencoded --out outputs/reencoded
```

The probe covers eight queries and 85 eligible products. Maximum absolute similarity difference across all three channels was below 0.00015 on the test GPU. The full fresh GPU run has not been certified. FP16 batching differences can change close decisions. `--reencoded` permits a fresh embedding checksum only. The official CSV hash gate remains mandatory and a mismatched output is rejected. No fallback to the official archive occurs.

## 9. Intermediate artifacts and checkpoints

See the [release manifest](assets/manifest.csv) for paths, sizes, SHA-256 and roles. [The development inventory](assets/upstream_inventory.csv) records historical source fingerprints. Only the released files are consumed by the portable commands.

| File | Access and use |
|---|---|
| `assets/retrieval/` | Included. Four numerical ranked streams, listwise coefficients and development matrix |
| `assets/upstream/` | Included. Market inputs, origin, four corrections and their coefficients |
| `assets/model/` | Included. Four trained safetensors, centers, pre-price scores, market state and channel similarities |
| `cache/mean_inference.npz` | Restricted, 647,663,420 bytes. Exact centered buyers and two galleries for full checkpoint scoring |
| `cache/mean_train.npz` | Restricted, 382,865,631 bytes. Exact buyer and gallery training inputs |

### Download the optional head-training and checkpoint inputs

[GitHub Release · Leaf384 features](https://github.com/kanghs9983/20262R0136DATA30400/releases/tag/leaf384-features) distributes the two archives in 11 authenticated encrypted parts. Use the **main branch** for the restoration tool. No Git LFS, sign-in or separate password is required. Put the original course file `train_gold.json` in `data/` and run:

```bash
python -m pip install cryptography==46.0.3
python restore_features.py
python verify_assets.py --private
```

The program fetches the encrypted parts only. It derives the AES-256-GCM key locally from the exact training file with a domain prefix, authenticates each part and checks both restored SHA-256 values. The training file never leaves your machine. If downloading manually, pass `--parts path/to/downloads`. Reserve about 1.1 GB for outputs. Anyone with the identical course file can unlock the features. Do not redistribute decrypted files or upload them to external services.

The two restricted files contain review-derived representations. They are unnecessary for both CPU reproduction routes and listwise refitting. The text encoder is an alternative way to compute inference features from course inputs. It does not regenerate the original buyer training archive.

## 10. Baseline experiments

In the baseline environment, use `bash run.sh baselines` for local validation. Use `bash run.sh baseline-csv bm25`, `bash run.sh baseline-csv dense` or `bash run.sh baseline-csv ltr` for separate predictions. The dense baseline starts with a 96-dimensional catalog TF-IDF decomposition. The LTR baseline fine-tunes the encoder with in-batch and BM25 negatives. These experiments are independent of the exact final replay.

## 11. Output verification

`check_submission.py` checks the header, query count and order, ten distinct valid items per row and catalog membership. `verify` also checks input fingerprints and both official digests. `python -B -m unittest test_predict_mean -q` checks protected positions, malformed seats and stable tie handling. The complete CSV was matched using the original archive, independent market replay, earlier-stage replay and fitted buyer heads. Byte equivalence verifies the archived submission, not the leaderboard service.

## 12. Computational requirements

The quick path uses CPU and NumPy only. Earlier stages use larger in-memory arrays, including 5,957,400 candidate positions. The optional text probe ran on an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB VRAM. Timings, minimum RAM and peak VRAM for a full rebuild have not been established.

## 13. Reproducibility notes

- The quick path is deterministic and contains no training. The portable training harness initializes Python and NumPy at 42. The neural harness also initializes PyTorch and CUDA at 42. The original buyer projection initialization and minibatch order deliberately replay seed 304149. Changing historical seeds would change the artifacts.
- The [historical code](model_source/) includes training, retrieval, calibration and export logic. It also contains original run guards, cache dependencies and source-hash checks. Use the root commands for grading. Full end-to-end retraining of all ancestors from the four course files remains unverified.
- The new E5 path pins the original v1 revision. Earlier v119/v121 signals are imported as archived scores. Their ancestry lacks complete training-input fingerprints. The presence of a research module or a directory name does not establish which checkpoint was used. See the [policy audit](report_materials/13_COMPLIANCE_AUDIT.md) for evidence and open questions.
- Historical notes describe the release at earlier dates. This README and the artifact manifest specify the current runnable scope. Keep case text, course data, credentials and unaggregated review vectors local.
