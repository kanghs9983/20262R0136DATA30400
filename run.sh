#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
method="${1:?method}"
student_id="${2:?student ID}"
shift 2

if [[ "$method" != fusion ]]; then
  exec python main.py predict --method "$method" --student-id "$student_id" "$@"
fi

if [[ $# -ne 0 || "$student_id" == *[!a-zA-Z0-9_-]* ]]; then
  echo 'Usage: bash run.sh fusion STUDENT_ID (letters, digits, hyphens, or underscores)' >&2
  exit 2
fi

work=outputs/fusion_run
ltr_options=(--method ltr --dimensions 192 --ltr-epochs 8)
rank_options=(--reverse-weight 0.5 --dense-candidates 180)

python main.py validate "${ltr_options[@]}" --out "$work/validation_ltr"
python main.py validate --method rerank --late-interaction "${rank_options[@]}" \
  --encoder "$work/validation_ltr/validate_ltr_model.joblib" --out "$work/validation_rerank"
python main.py predict "${ltr_options[@]}" --out "$work/metadata"
python main.py predict "${ltr_options[@]}" --document-mode title --out "$work/title"

metadata_encoder="$work/metadata/predict_ltr_model.joblib"
python main.py predict --method hybrid "${rank_options[@]}" --mutual-weight 0.15 \
  --encoder "$metadata_encoder" --extra-encoder "$work/title/predict_ltr_model.joblib" --out "$work/hybrid"
python main.py predict --method rerank "${rank_options[@]}" --late-interaction \
  --encoder "$metadata_encoder" --ranking-model "$work/validation_rerank/validate_rerank_model.joblib" \
  --out "$work/rerank"

submission="$work/${student_id}_final.csv"
python fuse_predictions.py "$work/rerank/predictions_rerank.csv" "$work/hybrid/predictions_hybrid.csv" --out "$submission"
python check_submission.py "$submission"
