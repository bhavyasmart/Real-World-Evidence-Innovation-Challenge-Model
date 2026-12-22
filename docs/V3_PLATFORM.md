# RWE V3 Research Platform — workstation to locked evaluation
This is the full project source, with the V2 data/clinical pipeline retained. The V3 additions are new methods and infrastructure, not proof of an NIH selection or award. Phase 2's exact evaluator interface and compute constraints have not been supplied. The user must select and scientifically justify one priority-area study per entry.

## What is new
- Scale synthetic OMOP from four to 4–50 sites, 50–100,000 artificial people per site configurable (practical limit depends on CPU RAM and storage). Randomized case mix, recording rates, lab availability, missing units, observation loss and outcome prevalence. Clearly tagged synthetic manifest. These are stress test records only.
- Advanced residual tabular neural network with 512-wide six residual blocks by default (~6M parameters, exact count saved); BF16 DDP, AdamW, cosine schedule, train-only elective-lab masking, gradient clipping, internal validation and worst-site Brier-aware early stopping. Final weights chosen only from training-tenant validation, calibration on a third disjoint portion. Logistic and existing MLP remain comparison methods. Bigger is not automatically better.
- Fixed holdouts, progressive permutations, site-level intervals, subgroup and calibration bins, attrition, drift and aggregate permutation sensitivity. Synthetic perturbations do not establish clinical robustness.
- Sealed release with expected SHA-256 registered separately; file and runtime source integrity checks. No patient rows in release. No tuning in the evaluation CLI. Hashes are integrity checks, not signatures or access controls.
- Local aggregate HTML research dashboard with interactive tabs, comparative metric cards, progression, subgroup, robustness, training history and provenance. No patient upload, diagnosis or remote API. Dashboard is separate from official evaluation.
- CPU offline evaluation Docker template, preflight scripts and reproducible recipe. Actual container/target CUDA execution requires testing.

## Workstation (Windows WSL2)
Use the V3 source in a fresh folder, not a mix with earlier code. WSL Ubuntu terminal:
```bash
cd /mnt/c/Users/EngTeam4/Documents/GitHub/Real-World-Evidence-Innovation-Challenge-Model
find scripts -name '*.sh' -type f -exec sed -i 's/\r$//' {} +
python3 -m venv ~/.venvs/rwe-v3
source ~/.venvs/rwe-v3/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-modeling.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . --no-deps
nvidia-smi
python scripts/gpu_preflight.py
torchrun --standalone --nproc-per-node=2 scripts/gpu_ddp_preflight.py
python scripts/check_challenge_alignment.py
python scripts/smoke_modeling.py
python scripts/check_v3.py
python -m pip freeze > environment-local.txt
```
The Windows driver must expose both GPUs in WSL. Do not install a separate Linux NVIDIA display driver. If NCCL fails on WSL, diagnose the collective rather than assuming the hardware test proved DDP works. No GPU execution was available during packaging.

## Run everything (synthetic)
```bash
# First run: 8 x 500 artificial persons; short GPU smoke:
N_PER_SITE=500 EPOCHS=5 WIDTH=128 DEPTH=2 BATCH_SIZE=128 bash scripts/run_v3_demo.sh kidney kidney_smoke

# Full proposed research architecture, 8 x 2000 = 16,000 synthetic persons:
N_PER_SITE=2000 EPOCHS=120 WIDTH=512 DEPTH=6 BATCH_SIZE=512 bash scripts/run_v3_demo.sh kidney kidney_full_v3

# Larger load test only after verifying CPU RAM, storage and runtime:
N_PER_SITE=10000 EPOCHS=120 WIDTH=512 DEPTH=6 BATCH_SIZE=512 bash scripts/run_v3_demo.sh kidney kidney_large_v3

# Separate cancer experiment (optional separate entry):
N_PER_SITE=2000 bash scripts/run_v3_demo.sh cancer cancer_full_v3
```
Keep the run name unique. Each run has its own isolated staging, artificial data, cohort, features, fixed holdout, model, logistic comparator, predictions, performance metrics, stress/drift reports, dashboard and sealed model. DDP replicas have 16 GB physical VRAM each; 32 GB is not one pooled accelerator. GPU use may be low because tabular features are small. Large data can bottleneck pandas preprocessing and host RAM. Do not scale artificially just to fill VRAM.

### Open dashboard
```bash
python -m rwe.dashboard serve --directory runs/kidney_full_v3/dashboard --port 8501
```
Open http://localhost:8501 in the host browser, or open the generated index.html locally. It uses no internet, uploads, or patient table access. Only share aggregate outputs after approved disclosure review. The static dashboard loads once; rebuild in a new directory for a new report.

## Genuine development data (not included)
Obtain access through authorized data agreements. The challenge brief identifies N3C as the eventual secure validation environment; it is not a public downloadable patient dataset. Other approved longitudinal OMOP cohorts can be used for Phase 1 only if they actually support the outcome and lookback. Cross-sectional lab datasets do not establish 24-month longitudinal kidney progression. Review OMOP vocabulary concept IDs, units, observation, censoring, site capture and endpoint definitions with clinical experts. No model trained on real records is provided.
Use at least several independent training and evaluation health systems where available, with held-out site identifiers fixed in advance. Reserve at least three evaluation sites for increasing heterogeneity. Ensure patient identity overlap is governed by the custodian. Approved source YAML must use absolute paths if --root is a new directory.
```bash
mkdir -p runs/approved_kidney
cp configs/sources.example.yaml runs/approved_kidney/sources.yaml
# Edit source YAML for authorized data, then:
python -m rwe.cli --root "$PWD/runs/approved_kidney" --config-dir "$PWD/configs" --study kidney run --sources runs/approved_kidney/sources.yaml
python -m rwe.modeling.cli prepare --study kidney --processed runs/approved_kidney/data/processed/kidney --out runs/approved_kidney/splits --source real-development --holdout-site HOSPITAL_C --holdout-site HOSPITAL_D --holdout-site HOSPITAL_E
FOLD=runs/approved_kidney/splits/fixed_pool
REG=runs/approved_kidney/data/processed/kidney/final_features.json
bash scripts/train_advanced.sh kidney "$FOLD/train.csv" "$REG" runs/approved_kidney/model real-development
```
Replace hospital IDs with actual predefined held-out IDs. Use the same predict/evaluate CLI as the synthetic script but real-development provenance and separately authorized directories. Evaluate a prespecified baseline; do not tune the final recipe after seeing holdout results. Never mix synthetic and real records or claim synthetic scores as accuracy.

## Training tenant → sealed model → evaluation tenant
Freeze the scientifically justified recipe and record its SHA-256 before official training. The supplied configs/phase2_recipe.json is a proposed recipe, not an approved selection. For actual Phase 2, adapt only to evaluator-approved interface before training. Within the approved training tenant, after harmonized features and labels are built:
```bash
python -m rwe.modeling.cli export-tenant --study kidney --role train --processed /train/processed/kidney --out /train/train.csv
python scripts/train_from_recipe.py --recipe configs/phase2_recipe.json --train /train/train.csv --registry /train/processed/kidney/final_features.json --out /train/model --source enclave-training
python -m rwe.modeling.phase2 seal --artifact /train/model --out /train/release
sha256sum /train/release/release.json
```
Register the manifest digest externally, transfer only authorized sealed files, mount read-only. Evaluation tenant:
```bash
python -m rwe.modeling.cli export-tenant --study kidney --role score --processed /eval/processed/kidney --out /eval/score.csv
# Set this from evaluator's registered digest, not from the possibly modified release:
EXPECTED_SHA=REPLACE_WITH_REGISTERED_SHA256
python -m rwe.modeling.phase2 verify --release /locked/release --expected-sha256 "$EXPECTED_SHA"
python -m rwe.modeling.phase2 score --release /locked/release --expected-sha256 "$EXPECTED_SHA" --data /eval/score.csv --out /eval/predictions.csv
# Evaluation authority only:
python -m rwe.modeling.cli export-tenant --study kidney --role labels --processed /eval/processed/kidney --out /eval/labels.csv
python -m rwe.modeling.phase2 assess --release /locked/release --expected-sha256 "$EXPECTED_SHA" --labels /eval/labels.csv --predictions /eval/predictions.csv --source enclave-evaluation --out /eval/metrics.json
```
Official predefined tenant and pool orders override local permutations. Score-only container never needs training or test labels. Evaluation does not fit/update the model; calibration slope/intercept reported are assessment statistics, never used to update probabilities. Ensure the evaluator can use the approved compute and source code. Do not use dashboard or stress commands on restricted data outside authorization.
Docker: Dockerfile.phase2 is CPU evaluation template; Dockerfile.phase2.offline requires an authorized wheelhouse containing all resolved Python/CPU Torch wheels and an approved base image. Build, audit, pin dependencies and image digest on the target platform. Runtime should be network-disabled, filesystem read-only except the approved output mount, release input read-only, and run non-root. These images have not been built here.

## Known limitations and readiness gates
- No real training data; synthetic smoke is not clinical evidence; clinical and vocabulary review mandatory. Decision thresholds are research defaults, not treatment guidance.
- Disjoint train / internal validation / calibration and independent evaluation; patient overlap across institutions remains custodian responsibility. Death/censoring sensitivity and outside-system events remain unresolved; binary recorded-event output is not a validated survival model.
- Actual two-GPU run, full Parquet ingest, actual Docker build, official N3C execution, privacy review and Phase 1 submission narrative remain pending.
- CPU tests demonstrate functionality, not Torch/NCCL performance. The advanced model is code-complete for testing, not clinically validated or officially Phase 2 approved. The existing experimental pathology package remains separate and is not integrated into the clinical model.
