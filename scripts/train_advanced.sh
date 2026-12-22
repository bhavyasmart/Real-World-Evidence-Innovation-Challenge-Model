#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then echo "Usage: bash scripts/train_advanced.sh STUDY TRAIN REGISTRY OUT SOURCE"; exit 2; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/gpu_preflight.py
torchrun --standalone --nnodes=1 --nproc-per-node=2 -m rwe.modeling.cli fit \
 --study "$1" --train "$2" --registry "$3" --out "$4" --source "$5" \
 --model residual --device cuda --precision bf16 --epochs "${EPOCHS:-120}" \
 --batch-size "${BATCH_SIZE:-512}" --width "${WIDTH:-512}" --depth "${DEPTH:-6}" \
 --patience "${PATIENCE:-15}" --mask-rate "${MASK_RATE:-0.12}" --seed "${SEED:-42}"
