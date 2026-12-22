#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then echo "Usage: $0 kidney|cancer TRAIN.csv REGISTRY.json OUTPUT_DIR synthetic|real-development|enclave-training"; exit 2; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/gpu_preflight.py
torchrun --standalone --nnodes=1 --nproc-per-node=2 -m rwe.modeling.cli fit --study "$1" --train "$2" --registry "$3" --out "$4" --source "$5" --model mlp --device cuda --precision bf16 --batch-size "${BATCH_SIZE:-256}" --epochs "${EPOCHS:-30}"
