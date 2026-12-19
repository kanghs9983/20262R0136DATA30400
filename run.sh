#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
case "${1:-help}" in
  grade)
    shift
    "$PYTHON" verify_assets.py
    "$PYTHON" predict_mean.py "$@"
    "$PYTHON" reproduce.py verify "$@"
    "$PYTHON" fit_listwise.py
    "$PYTHON" score_v649.py
    "$PYTHON" reproduce.py inference --upstream "$@"
    "$PYTHON" reproduce.py verify --csv outputs/inference/2024320335_final.csv "$@"
    ;;
  final)
    shift
    "$PYTHON" predict_mean.py "$@"
    ;;
  inference|verify)
    "$PYTHON" reproduce.py "$@"
    ;;
  encode)
    shift
    "$PYTHON" encode_leaf.py "$@"
    ;;
  train)
    shift
    if [[ $# -eq 0 || "${1:-}" == "listwise" ]]; then
      if [[ $# -gt 0 ]]; then shift; fi
      "$PYTHON" fit_listwise.py "$@"
    else
      if [[ "${1:-}" == "heads" ]]; then shift; fi
      "$PYTHON" train_heads.py "$@"
    fi
    ;;
  baselines)
    shift
    for method in bm25 dense ltr; do
      "$PYTHON" main.py validate --method "$method" "$@"
    done
    ;;
  baseline-csv)
    method="${2:?Missing baseline method (bm25, dense, ltr)}"
    shift 2
    case "$method" in bm25|dense|ltr) ;; *) exit 2 ;; esac
    "$PYTHON" main.py predict --method "$method" --student-id 2024320335 --out "outputs/$method" "$@"
    ;;
  *)
    printf '%s\n' "bash run.sh final [--data data] [--archive PATH]" \
      "bash run.sh grade [--data data]" \
      "bash run.sh verify [--data data] [--csv PATH]" \
      "bash run.sh inference [--upstream] [--data data] [--features PATH] [--heads DIR]" \
      "bash run.sh encode --model DIR [--probe]" \
      "bash run.sh train [listwise]" \
      "bash run.sh train heads [--features cache/mean_train.npz] [--out DIR]" \
      "bash run.sh baselines [--data data]" \
      "bash run.sh baseline-csv {bm25|dense|ltr} [--data data]"
    ;;
esac
