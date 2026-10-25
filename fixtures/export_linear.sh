#!/usr/bin/env bash
# Turns weights that oracle.Train saved into a linear ONNX model, with export_linear.py. It needs
# Python 3 with the onnx and numpy packages: `python3 -m pip install onnx numpy`. PYTHON chooses
# the interpreter (python3 by default).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -ne 2 ]]; then
  echo "usage: $(basename "$0") WEIGHTS.txt OUTPUT.onnx" >&2
  exit 2
fi
"${PYTHON:-python3}" "$HERE/export_linear.py" "$1" "$2"
