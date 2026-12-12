#!/usr/bin/env bash
# End-to-end demo on SYNTHETIC data (never use for performance claims).  Usage: scripts/demo.sh kidney|cancer
set -euo pipefail
STUDY=${1:-kidney}
export PYTHONPATH=src
python -m rwe.cli --study "$STUDY" synth --out "data/raw/synthetic_$STUDY" --n 400 --force
python -m rwe.cli --study "$STUDY" run --sources "data/raw/synthetic_$STUDY/sources.yaml" --simulate
echo; echo "Outputs: data/processed/$STUDY/  reports/$STUDY/  reports/ingest/"
