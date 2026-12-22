# RWE clinical prediction: local training and validation

## Scope
This addition supports two separate studies already defined in the repository:
- Kidney: 24-month recorded sustained eGFR decline or kidney failure in the existing CKD 3–4 cohort.
- Cancer: 30-day recorded acute-care utilization after systemic therapy in the existing breast-cancer cohort.

Choose one study per challenge submission. The existing pathology-image package (kidney_ai) remains separate and unchanged: its image models are NOT integrated into the clinical prediction and its original trainers are NOT dual-GPU upgraded. A small clinical tabular model does not require 32 GB of VRAM; the CPU logistic baseline may outperform a neural model. Select using predeclared development criteria, not blind evaluation results.

## 1. Environment on your workstation
Recommended: Linux x86_64, Python 3.11, two RTX 5070 Ti GPUs, recent NVIDIA driver compatible with CUDA 12.8, adequate disk/RAM for the OMOP data. Native Windows NCCL DDP is not supported by this recipe; use Linux or WSL2 with working NVIDIA GPU passthrough (verify both devices). No GPU memory is pooled: DDP replicates the model and distributes batches.

From the repository root:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-modeling.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . --no-deps
nvidia-smi
python scripts/gpu_preflight.py
python scripts/smoke_modeling.py
python -m pip freeze > environment-local.txt
```
PyTorch 2.7 introduced Blackwell-compatible CUDA 12.8 wheels: https://pytorch.org/blog/pytorch-2-7/
The above is a proposed installation target; the exact target machine and package installation have not been tested here. Preserve the actual resolved environment after testing. Do not install the legacy requirements.txt in the same environment without checking conflicts. The GPU preflight tests BF16 kernels on both devices, not NCCL; the first torchrun is the NCCL test.

## 2. Exercise the original data pipeline (synthetic only)
Run from a fresh copy or isolated root so old staged sources never enter the cohort:
```bash
python -m rwe.cli --study kidney synth --out data/raw/kidney_demo --n 500 --seed 42
python -m rwe.cli --study kidney run --sources data/raw/kidney_demo/sources.yaml
python -m rwe.modeling.cli prepare --study kidney --processed data/processed/kidney --out data/processed/kidney_dev --source synthetic
cat data/processed/kidney_dev/splits.json
```
Read splits.json: use an available site_N folder. The temporal fold uses a 730-day (kidney) or 30-day (cancer) label-maturation gap and may be skipped if insufficient data. Source labeling is an operator declaration; never label synthetic patients as real. Existing OMOP cohort rules and concept sets must be clinically/vocabulary reviewed BEFORE real modeling.

## 3. Train on two GPUs
```bash
STUDY=kidney
FOLD=data/processed/${STUDY}_dev/site_0
REG=data/processed/${STUDY}/final_features.json
bash scripts/train_dual_gpu.sh "$STUDY" "$FOLD/train.csv" "$REG" reports/kidney_mlp_site0 synthetic
```
This runs one process per GPU, NCCL, BF16 autocast, 256 records per GPU (approximately 512 global batch), AdamW, cosine decay, gradient clipping and 30 fixed epochs. Use BATCH_SIZE=128 EPOCHS=5 for a first smoke run; use new artifact directories for every run. The implementation saves final weights, not resumable optimiser checkpoints. Exact reproducibility across GPU architectures or world sizes is not promised.

CPU baseline:
```bash
python -m rwe.modeling.cli fit --study "$STUDY" --train "$FOLD/train.csv" --registry "$REG" --out reports/kidney_logistic_site0 --source synthetic --model logistic
```
Train only on the designated training data. The registry comes from the existing feature builder, but its globally audited final_features list is deliberately ignored: availability selection, missing-value imputation, scaling and missingness indicators are learned on the fit subset only. A separate stratified calibration subset learns regularized sigmoid calibration. No test data is passed to fit. Clinical inputs are registry features, never patient/site IDs or labels. A fixed 0.5 threshold is reported for reproducibility, not a clinical action threshold.

## 4. Frozen inference and independent evaluation
```bash
python -m rwe.modeling.cli predict --artifact reports/kidney_mlp_site0 --data "$FOLD/score.csv" --out reports/kidney_mlp_site0/predictions.csv
python -m rwe.modeling.cli evaluate --artifact reports/kidney_mlp_site0 --labels "$FOLD/test.csv" --predictions reports/kidney_mlp_site0/predictions.csv --out reports/kidney_mlp_site0/metrics.json --source synthetic
```
Repeat on each available development site fold (train from scratch within each respective training fold) and temporal fold. Run the same commands for the baseline with its artifact path. Never combine fold scores as if they came from one fixed model. For an independent pooled holdout, fit once on a distinct development partition then score the combined holdout once, and run evaluate; the progressive pooling uses nested ordered prefixes from up to 20 prespecified site permutations, with changes relative to the initial two-site pool. These are local development plans, not official NIH permutations. Report cross-site metric ranges, ordered progressive pooling, discrimination (AUROC/AUPRC), Brier, log-loss, calibration slope/intercept, 10-bin ECE, sensitivity/specificity/PPV and subgroup metrics for age and recorded sex. Small samples/events are flagged without metrics. Overall/site percentile bootstrap intervals (200 default, stratified by outcome) are implemented; they do not capture across-health-system uncertainty or establish fairness.

For a real dataset, use the original ingest workflow with approved data, and prepare using --source real-development. Do not copy raw clinical data, IDs, predictions or fitted artifacts outside authorized storage. Use new directories and separate mounts for development/holdout. Re-identification across different sites is not solved by site-namespaced IDs; ensure cross-site patient duplication is controlled by the data custodian.

## 5. Phase 2 execution
Official N3C instructions and schema/compute allocation are still needed. The intended execution boundary is: designated training tenant -> verified feature registry and training table -> train once -> lock artifact.json and weights.pt (if neural) -> read-only artifact mount -> each site/pooled evaluation tenant scores without retraining or calibration changes. Model input may be CSV or Parquet and needs unique person_id, site_id, and selected numeric feature columns for scoring, with training/labels additionally requiring outcome (0/1) and in_primary (boolean). Use --source enclave-training and enclave-evaluation only within approved enclave processes. The evaluator must generate feature tables using identical, reviewed definitions; no need to run development prepare in the official evaluation environment. The separate modeling Dockerfile is a CPU inference/training template; build from approved packages and lock image digest after testing. It has not been built here. Keep data and models private and obey enclave disclosure review; aggregate site names and small counts may themselves be restricted. The output is research-only, not a clinical decision tool.

## 6. Submission blockers
- No real dataset was in the archive. The artificial smoke exercise is not internal clinical evidence, and no challenge performance or prize eligibility is established.
- Existing OMOP concept IDs, units, cohort definitions, follow-up and competing death need review. The kidney AKI exclusion was changed to a causal look-back; unknown sex is not silently assigned male for eGFR. The new ascertainment/follow-up rules require clinical review and outside-system outcome capture remains unresolved.
- The run entrypoint now rejects obsolete staged sites; still isolate each run. Review data custodian-approved de-duplication, censoring and outcomes.
- GPU/DDP, parquet/OMOP end-to-end, original test suite and container execution were not executable in the current environment (PyTorch, pyarrow, pytest and target GPUs absent). The CPU model's tabular smoke test and both in-memory OMOP synthetic cohort/feature checks passed; source compiles. No accuracy is claimed.
- Before submission: use real approved development data; record actual environment and model hashes; run the included confidence-interval and missingness perturbation analyses on real approved development data, and clinically review calibration/thresholds, independent external evidence, and the required Phase 1 narrative. No transfer to N3C or download of restricted data is attempted.
- The supplied challenge brief requires one priority area per entry and states monetary prize eligibility restrictions for non-U.S. citizens/non-permanent residents, though eligible teams may include them. Verify your team's eligibility and current official instructions with NIH.

## 7. Files added
- src/rwe/modeling/core.py: fitting utilities, train-only transforms and metrics.
- src/rwe/modeling/neural.py: BF16 DDP MLP.
- src/rwe/modeling/cli.py: preparation, train, predict, evaluate.
- scripts/train_dual_gpu.sh, gpu_preflight.py, smoke_modeling.py
- requirements-modeling.txt, Dockerfile.modeling, docs/TRAINING.md
