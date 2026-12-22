#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
if ! python -c 'import pandas, numpy, sklearn, yaml' 2>/dev/null; then
 python3 -m venv "$HOME/.venvs/rwe-studio"
 source "$HOME/.venvs/rwe-studio/bin/activate"
 python -m pip install -r requirements-modeling.txt
fi
python studio.py
