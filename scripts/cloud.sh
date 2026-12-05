#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="$PWD/.cache/huggingface"
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.cache/tmp"
mkdir -p runs/cloud runs/logs "$TMPDIR"
action=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
py=.venv/bin/python
case "$action" in
  setup|doctor|download|infer|train|evaluate|test)
    exec > >(tee -a "runs/logs/cloud-$action.log") 2>&1 ;;
esac
case "$action" in
  setup)
    python3.11 -m venv .venv
    python3.11 scripts/budget.py run -- "$py" -m pip install -r requirements-cloud.lock
    "$py" -m pip check
    "$py" -m pip freeze > runs/cloud/environment.txt
    "$py" -m restoreground.cloud doctor
    ;;
  verify)
    "${PYTHON:-python3.11}" scripts/verify_bundle.py
    ;;
  budget)
    python3 scripts/budget.py "$@"
    ;;
  doctor)
    "$py" -m restoreground.cloud doctor
    ;;
  download)
    "$py" scripts/budget.py run -- "$py" -m restoreground.cloud download
    ;;
  infer)
    "$py" scripts/budget.py run -- "$py" -u -m restoreground.inference "$@"
    ;;
  train)
    "$py" scripts/budget.py run -- "$py" -u -m restoreground.training "$@"
    ;;
  evaluate)
    "$py" -m restoreground.evaluation
    ;;
  test)
    "$py" -m pytest -q
    ;;
  *)
    echo 'Use verify, budget, setup, doctor, download, infer, train, evaluate or test.'
    exit 2
    ;;
esac
