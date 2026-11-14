#!/usr/bin/env bash
# Activate your Python environment BEFORE invoking this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
# Verified for the current Ubuntu EGL renderer; set 0 to override on other setups.
export COFFEE_VIDEO_FLIP_VERTICAL="${COFFEE_VIDEO_FLIP_VERTICAL:-1}"
mode="${1:-smoke}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  check) exec python scripts/check_env.py --config configs/stable_smoke.yaml "$@" ;;
  smoke) exec python scripts/train_stable.py --config configs/stable_smoke.yaml "$@" ;;
  train) exec python scripts/train_stable.py "$@" ;;
  control) exec python scripts/train.py --config configs/stable_control.yaml "$@" ;;
  upright) exec python scripts/train.py --config configs/upright_50k.yaml "$@" ;;
  upright-smoke) exec python scripts/train.py --config configs/upright_smoke.yaml "$@" ;;
  retrain) exec python scripts/train.py --config configs/approach_settle_300k.yaml "$@" ;;
  retrain-smoke) exec python scripts/train.py --config configs/approach_settle_smoke.yaml "$@" ;;
  eval) exec python scripts/evaluate.py "$@" ;;
  plot) exec python scripts/plot_results.py "$@" ;;
  *) echo 'Usage: bash scripts/run_stable_ubuntu.sh {check|smoke|train|control|upright|upright-smoke|retrain|retrain-smoke|eval|plot} [arguments]' >&2; exit 2 ;;
esac
