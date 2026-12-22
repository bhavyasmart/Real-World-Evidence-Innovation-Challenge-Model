#!/usr/bin/env bash
# A complete synthetic-only run; genuine data must use separately authorized roots.
set -euo pipefail
STUDY="${1:-kidney}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
RUN="$ROOT_DIR/runs/${2:-${STUDY}_v3_demo}"
if [[ -e "$RUN" ]]; then echo "Choose a new run name: $RUN exists"; exit 2; fi
mkdir -p "$RUN"
python -m rwe.synthetic.scale --study "$STUDY" --out "$RUN/artificial" --sites 8 --per-site "${N_PER_SITE:-2000}" --seed 42 --format parquet
python -m rwe.cli --root "$RUN" --config-dir "$ROOT_DIR/configs" --study "$STUDY" run --sources "$RUN/artificial/sources.yaml"
PROCESSED="$RUN/data/processed/$STUDY"
python -m rwe.modeling.cli prepare --study "$STUDY" --processed "$PROCESSED" --out "$RUN/splits" --source synthetic --holdout-site site_04 --holdout-site site_05 --holdout-site site_06 --holdout-site site_07
FOLD="$RUN/splits/fixed_pool"
REG="$PROCESSED/final_features.json"
ART="$RUN/model"
bash scripts/train_advanced.sh "$STUDY" "$FOLD/train.csv" "$REG" "$ART" synthetic 2>&1 | tee "$RUN/training.log"
python -m rwe.modeling.cli predict --artifact "$ART" --data "$FOLD/score.csv" --out "$RUN/predictions.csv"
python -m rwe.modeling.cli evaluate --artifact "$ART" --labels "$FOLD/test.csv" --predictions "$RUN/predictions.csv" --pool-plan "$FOLD/pool_plan.json" --source synthetic --out "$RUN/metrics.json"
# Prespecified logistic comparator; never choose/tune the frozen model from these held-out scores.
python -m rwe.modeling.cli fit --study "$STUDY" --train "$FOLD/train.csv" --registry "$REG" --out "$RUN/baseline" --source synthetic --model logistic
python -m rwe.modeling.cli predict --artifact "$RUN/baseline" --data "$FOLD/score.csv" --out "$RUN/baseline_predictions.csv"
python -m rwe.modeling.cli evaluate --artifact "$RUN/baseline" --labels "$FOLD/test.csv" --predictions "$RUN/baseline_predictions.csv" --pool-plan "$FOLD/pool_plan.json" --source synthetic --out "$RUN/baseline_metrics.json"
python -m rwe.modeling.cli stress --artifact "$ART" --data "$FOLD/score.csv" --labels "$FOLD/test.csv" --source synthetic --out "$RUN/stress.json"
python -m rwe.modeling.diagnostics --artifact "$ART" --data "$FOLD/score.csv" --out "$RUN/diagnostics.json"
python -m rwe.dashboard build --metrics "$RUN/metrics.json" --artifact "$ART/artifact.json" --stress "$RUN/stress.json" --diagnostics "$RUN/diagnostics.json" --baseline "$RUN/baseline_metrics.json" --out "$RUN/dashboard"
python -m rwe.modeling.phase2 seal --artifact "$ART" --out "$RUN/sealed_model"
echo "Run complete: $RUN"
