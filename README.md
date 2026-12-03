# DATA304: review-to-product retrieval

Given five reviews, retrieve ten distinct product IDs from the complete 50,000-product catalog. The metric is Recall@10. This repository contains code and experiment records; the report will be written separately later.

## Environment

Verified on Windows, Python 3.13.11, CPU. Use Python 3.13 for the pinned environment. Commands below run from the DATA304 directory. `main.py` also resolves its default data/output/cache directories correctly when invoked from the parent directory.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest test_pipeline -v
```

If using the already configured Python in this workspace, replace `.\.venv\Scripts\python.exe` with `python`. The CPU wheel has version `2.9.1+cpu`, which satisfies `torch==2.9.1`.

## Data

Put the provided `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt` under `data/`. Counts: 50,000 products, 20,000 labeled queries, 19,858 test queries, 500 category paths. Each query has five reviews. Data and model caches are excluded from Git.

No CSV template is needed. The official notebook defines the header as `query_id,item_id_1,...,item_id_10`. Output preserves test query order and contains distinct catalog IDs. An optional `--template path.csv` supports an existing template. `dummy_baseline.ipynb` remains unchanged.

## Methods

- `bm25`: lexical retrieval, k1=1.2 and b=0.75; title included twice, plus store, features, description. Query term counts weight the combined five-review query. The shared catalog vocabulary retains up to 40,000 most frequent terms for these initial CPU experiments.
- `dense`: shared trainable PyTorch bi-encoder. Catalog TF-IDF and 96-dimensional SVD initialize an embedding table. Two independently word-dropped views of catalog documents train the encoder using symmetric in-batch contrastive cross-entropy (temperature 0.07). Retrieval uses cosine similarity across all catalog products.
- `ltr`: starts from exactly the same dense checkpoint and fine-tunes the entire embedding table using labeled review/product pairs. Listwise cross-entropy uses in-batch positive products and a BM25 hard negative for each query. Gold IDs are excluded from hard negatives, and candidate IDs are deduplicated. Both review and product encodings receive gradients.
- `lsa` and `scale`: retained older ablations (fixed SVD, and fixed SVD with learned diagonal scoring weights). These are not the neural `dense` / `ltr` experiments.

The neural encoder is a lightweight bag-of-embeddings model, not BERT or a Transformer. It is initialized and trained solely on supplied catalog metadata; no downloaded pretrained weights or external task data are used. Rating, timestamps, helpfulness, category labels, and test reviews are currently unused for training. Test-review training is permitted by the assignment but not required.

## Reproduce validation

```powershell
python main.py validate --method bm25
python main.py validate --method dense
python main.py validate --method ltr
```

Every method uses the same product-group split: seed 42, 16,000 training queries and 4,000 validation queries. Retrieval always searches all 50,000 products. The dense pretraining sees catalog metadata only; LTR sees training reviews/labels only, not validation reviews or labels. Validation labels are used only to compute metrics.

Defaults: 96 dimensions, dense pretraining 2 epochs, LTR 3 epochs, batch size 128, learning rate 0.001, 4 CPU threads. Override with `--dimensions`, `--dense-epochs`, `--ltr-epochs`, `--batch-size`, `--learning-rate`, `--threads`. Python, NumPy, and PyTorch seeds are fixed, deterministic PyTorch algorithms are enabled, and score ties use catalog order. Different library/hardware versions may still change floating-point results.

`outputs/validation_METHOD.csv` contains gold IDs, hit flags, and top ten predictions. `outputs/validate_METHOD_metrics.json` records the measured score, configuration, versions, validation query IDs, and runtime. `cache/dense_HASH.joblib` reuses metadata pretraining, keyed by catalog text, vocabulary, and training configuration. `outputs/validate_METHOD_model.joblib` saves neural preprocessing, full encoder weights, training query IDs, and loss history. Load only joblib files produced locally or from a trusted source.

## Predict and submit

```powershell
python main.py predict --method bm25 --student-id YOUR_STUDENT_ID --out outputs/bm25
python main.py predict --method dense --student-id YOUR_STUDENT_ID --out outputs/dense
python main.py predict --method ltr --student-id YOUR_STUDENT_ID --out outputs/ltr
```

Prediction retrains LTR on all 20,000 labeled queries and uses the same catalog-only dense checkpoint. Files are named `YOUR_STUDENT_ID_final.csv`. If the student ID is omitted, the reviewable file is named `predictions_METHOD.csv`; rename it to the required filename before submission. Linux/macOS: `bash run.sh bm25 YOUR_STUDENT_ID --out outputs/bm25`.

Submit all three approaches to Kaggle manually and record their actual Recall@10 scores. Local validation scores are not Kaggle scores. No Kaggle upload is performed by this code.

## Experiment records

Measured on the shared 4,000-query validation split (full 50,000-product retrieval):

| Method | Local Recall@10 | Hits | Kaggle Recall@10 |
|---|---:|---:|---|
| BM25 | 0.18750 | 750 / 4,000 | Not submitted |
| Neural dense | 0.02275 | 91 / 4,000 | Not submitted |
| Neural dense + listwise LTR | 0.40150 | 1,606 / 4,000 | Not submitted |

The metadata-only contrastive dense baseline underperforms BM25. Supervised LTR substantially improves matching on this split; this does not establish the hidden test score. All methods have the same held-out products and catalog search space.

See `outputs/*_metrics.json`, `outputs/experiment_summary.csv`, and the Git-tracked `experiment_results.csv` for measured runs. Kaggle fields remain blank until actual leaderboard results exist. Model checkpoints for validation and full-data prediction have different filenames.

Run all three comparisons with `python experiments.py --action validate`, or all three full-test predictions with `python experiments.py --action predict --student-id YOUR_STUDENT_ID`. `--action both` runs both stages. Refresh the summary without training with `python experiments.py --action summary`. Check an individual CSV with `python check_submission.py outputs/bm25/predictions_bm25.csv`.

## Recall improvement experiments

The experiments reuse the 4,000 validation queries above. `hybrid` combines LTR cosine scores with word-and-bigram BM25 and title TF-IDF using weighted reciprocal ranks. An optional reverse penalty uses only unlabeled target queries to downweight products that score highly for many queries. This correction is recomputed separately for validation and test. `rerank` learns a pointwise relevance score from a separate subset of labeled training queries that its first-stage encoder has not seen. It uses retrieval scores, per-review similarities, and title character n-grams. `--late-interaction` adds bidirectional MaxSim over the LTR word vectors.

Reproduce the metadata and title LTR checkpoints and evaluate their combination:

```powershell
python main.py validate --method ltr --dimensions 192 --ltr-epochs 8 --out outputs/experiments/ltr192
python main.py validate --method ltr --dimensions 192 --ltr-epochs 8 --document-mode title --out outputs/experiments/title192
python main.py validate --method hybrid --encoder outputs/experiments/ltr192/validate_ltr_model.joblib --extra-encoder outputs/experiments/title192/validate_ltr_model.joblib --reverse-weight 0.5 --dense-candidates 180 --out outputs/experiments/title_ensemble
```

Add reciprocal product-to-query evidence and compare against the learned reranker:

```powershell
python main.py validate --method hybrid --encoder outputs/experiments/ltr192/validate_ltr_model.joblib --extra-encoder outputs/experiments/title192/validate_ltr_model.joblib --reverse-weight 0.5 --mutual-weight 0.15 --dense-candidates 180 --out outputs/experiments/mutual_ensemble
python main.py validate --method rerank --encoder outputs/experiments/ltr192/validate_ltr_model.joblib --dimensions 192 --ltr-epochs 8 --reverse-weight 0.5 --dense-candidates 180 --late-interaction --out outputs/experiments/rerank192
python fuse_predictions.py outputs/experiments/rerank192/validation_rerank.csv outputs/experiments/mutual_ensemble/validation_hybrid.csv --validation --out outputs/experiments/fused/validation_fusion.csv
```

| Configuration | Local Recall@10 |
| --- | ---: |
| Original metadata LTR, 96 dimensions | 0.40150 |
| Metadata LTR, 192 dimensions and 8 epochs | 0.46700 |
| Title LTR, 192 dimensions and 8 epochs | 0.38250 |
| Resumed metadata LTR with mined negatives and partial reviews | 0.44225 |
| Metadata LTR + lexical fusion | 0.50000 |
| Metadata LTR + lexical fusion + reverse penalty | 0.53675 |
| Metadata/title LTR + lexical fusion + reverse penalty | 0.57175 |
| Metadata/title LTR + lexical fusion + reciprocal retrieval | 0.57675 |
| Pointwise reranker with MaxSim and reverse penalty | 0.58500 |
| Equal reciprocal-rank fusion of the last two results | **0.59725** |

The metadata/title LTR ensemble included the gold item in its candidate pool for 3,840 of 4,000 validation queries. The final fusion placed 2,389 gold items in the top ten. The validation split was reused for experimental choices.

The `v01_fusion` submission scored **0.66703 Recall@10** on the Kaggle leaderboard, as reported by the submitter. Its local validation score was **0.59725**.

The `v02_context_fusion` submission added a contextual BERT bi-encoder fine-tuned on the provided training pairs. BERT scored **0.37775** alone in local validation. Candidate score fusion and soft competition raised local Recall@10 to **0.62450** (2,498 of 4,000). The submitted fusion scored **0.66653** on Kaggle, as reported by the submitter. The highest measured Kaggle score remains **0.66703** from `v01_fusion`.

To reproduce `v02`, generate the LTR and pointwise reranker checkpoints using the commands below, then add `--score-dump` to both prediction commands. Use the corresponding checkpoint paths in these commands. Run `contextual.py` with CUDA-enabled PyTorch and `transformers==4.53.3`.

```powershell
python main.py predict --method hybrid --encoder outputs/experiments/ltr192_test/predict_ltr_model.joblib --extra-encoder outputs/experiments/title192_test/predict_ltr_model.joblib --reverse-weight 0.5 --mutual-weight 0.15 --dense-candidates 180 --out outputs/v02/hybrid_test --score-dump outputs/v02/hybrid_test/graph.npz
python main.py predict --method rerank --encoder outputs/experiments/ltr192_test/predict_ltr_model.joblib --ranking-model outputs/experiments/rerank192/validate_rerank_model.joblib --reverse-weight 0.5 --dense-candidates 180 --late-interaction --out outputs/v02/rerank_test --score-dump outputs/v02/rerank_test/graph.npz
python contextual.py predict --mining-encoder outputs/experiments/ltr192_test/predict_ltr_model.joblib --epochs 3 --batch-size 40 --out outputs/v02/context_test
python score_graph.py outputs/v02/rerank_test/graph.npz outputs/v02/hybrid_test/graph.npz --context outputs/v02/context_test/graph.npz --context-weight 0.45 --capacity 0.2 --out outputs/v02/YOUR_STUDENT_ID_final.csv
python check_submission.py outputs/v02/YOUR_STUDENT_ID_final.csv
```

Run `bash run.sh fusion YOUR_STUDENT_ID` to train the models and generate a checked submission at `outputs/fusion_run/YOUR_STUDENT_ID_final.csv`. The equivalent PowerShell steps below use the full 20,000-query training set for both test LTR encoders and the reranker checkpoint from the validation recipe.

```powershell
python main.py predict --method ltr --dimensions 192 --ltr-epochs 8 --out outputs/experiments/ltr192_test
python main.py predict --method ltr --dimensions 192 --ltr-epochs 8 --document-mode title --out outputs/experiments/title192_test
python main.py predict --method hybrid --encoder outputs/experiments/ltr192_test/predict_ltr_model.joblib --extra-encoder outputs/experiments/title192_test/predict_ltr_model.joblib --reverse-weight 0.5 --mutual-weight 0.15 --dense-candidates 180 --out outputs/experiments/mutual_ensemble_test
python main.py predict --method rerank --encoder outputs/experiments/ltr192_test/predict_ltr_model.joblib --ranking-model outputs/experiments/rerank192/validate_rerank_model.joblib --reverse-weight 0.5 --dense-candidates 180 --late-interaction --out outputs/experiments/rerank192_test
python fuse_predictions.py outputs/experiments/rerank192_test/predictions_rerank.csv outputs/experiments/mutual_ensemble_test/predictions_hybrid.csv --out outputs/experiments/fused/YOUR_STUDENT_ID_final.csv
python check_submission.py outputs/experiments/fused/YOUR_STUDENT_ID_final.csv
```

The reranker checkpoint from the validation recipe is trained exclusively with labeled queries from that run's training partition. It is reused with the full-data LTR encoder for test prediction.

## Course SageMaker Notebook

Sign into the course IAM console, use **N. Virginia (`us-east-1`)**, and select your assigned instance under **SageMaker AI → Applications and IDEs → Notebooks**. Start it, wait for **InService**, and choose **Open JupyterLab**. This lab runs the supplied notebook in the `conda_pytorch` kernel on an NVIDIA L4 with 24 GB of VRAM. Keep the project under `/home/ec2-user/SageMaker` and stop the instance when finished.

Generate the transfer archive locally with `python sagemaker/package.py`. Upload `outputs/aws/DATA304_SageMaker.zip` to the course JupyterLab file browser, open a JupyterLab terminal, and run `unzip -n DATA304_SageMaker.zip`. Open `DATA304_L4/DATA304_L4.ipynb` and run the cells with `conda_pytorch`. The cells verify CUDA, install the needed packages, and run the contextual validation. The notebook saves the measured validation score, model checkpoint, and candidate scores in `DATA304_L4/outputs/context_validate`.

Use VS Code for local edits and the course JupyterLab for GPU runs. The AWS Remote IDE integration is for SageMaker Studio spaces, and the course restricts this account to its assigned Notebook instance. The transfer archive includes course review files and is intended only for that course notebook.

## Submission requirements

Deadline: 2026-12-19 23:59 KST. Kaggle CSV: studentID_final.csv; team name: assigned User ID in User_IDs.xlsx. LMS: English report PDF (at most 8 pages) and GitHub link. Repository name: 20262R0136DATA30400. Include exact reproduction commands and links for any large required artifacts. At least 10 meaningful GitHub commits qualify for the stated 2% extra credit. The report needs a framework figure, design rationale, training process, Kaggle comparison of BM25/dense/LTR, and at least one success and one failure case.

Keep all review processing local. Use only supplied task data. External code-related LLM API calls, if any, are limited by the assignment to GPT-4o mini and 1,000 calls total, with prompts and outputs retained. This pipeline makes no external LLM calls.
