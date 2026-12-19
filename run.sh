#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
case "${1:-help}" in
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
    "$PYTHON" train_heads.py "$@"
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
      "bash run.sh verify [--data data] [--csv PATH]" \
      "bash run.sh inference [--upstream] [--data data] [--features PATH] [--heads DIR]" \
      "bash run.sh encode --model DIR [--probe]" \
      "bash run.sh train [--features cache/mean_train.npz] [--out DIR]" \
      "bash run.sh baselines [--data data]" \
      "bash run.sh baseline-csv {bm25|dense|ltr} [--data data]"
    ;;
esac
