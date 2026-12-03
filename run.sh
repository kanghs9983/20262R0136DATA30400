#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python main.py predict --method "${1:?method}" --student-id "${2:?student ID}" "${@:3}"
