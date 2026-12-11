#!/usr/bin/env bash
# Full experiment on Linux/macOS. Extra options are passed through, e.g.:
#   ./run_all.sh --smoke-test
#   ./run_all.sh --seeds 42 43 44
set -e
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
python run_all.py --data data "$@"
