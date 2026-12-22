# Alignment to submitted NIH RWE Innovation Challenge brief
## Submission scope and recommended entry
One clinical prediction question per entry. Kidney progression and breast cancer acute-care are supported separately; do not combine them in one entry. Choose kidney for initial development if suitable longitudinal EHR records are available. This is a research model targeting recorded outcomes at fixed horizons in the existing study cohort, not medical advice or a cleared device. Development workflow must be assessed for actual transportability rather than assuming GPU training improves clinical performance.

## Phase 1 traceability
| Rubric (points) | Code / evidence | Remaining requirement |
| --- | --- | --- |
| Technical rigor (25) | OMOP cohort, fixed look-back, causal AKI rule, explicit missing unit handling, isolated fit/calibration, date embargo, patient-level partitions | Clinical/vocabulary review of endpoints, observation, competing risks and data capture. |
| Reproducibility (20) | Config YAML, seeds, hashes, locked model, CPU/GPU recipe, explicit schemas, smoke tests | Pin resolved dependencies/environment, run GPU and container, reproduce results on actual approved data. |
| Internal validation (20) | Temporal and held-site development splits, fixed holdout pool, AUROC/AUPRC/Brier/ECE, bootstrap CIs, subgroup metrics, stress | No real internal performance evidence in archive; execute and report limitations. |
| Multi-site execution (20) | Harmonized predictors, tenant export, offline artifact scoring, CPU container template | Validate actual enclave access, tenant schema/compute, packaging and disclosure rules. |
| Generalizable impact (15) | Routine clinical inputs, missing indicators, availability-based train-only feature selection | Establish data availability and external clinical evidence. |

## Phase 2 traceability
| Rubric (points) | Implementation |
| --- | --- |
| Execution consistency (15) | Separate export/fit/predict/evaluate commands; model weights checksummed; repeat scoring smoke test. Identical code and read-only artifact required across isolated evaluation tenants. |
| Baseline performance (15) | First two sites in each predefined local permutation plus logistic baseline on development data. |
| Increasing heterogeneity (20) | Nested progressive prefixes, deltas relative to initial pooled baseline, fixed synthetic missingness/measurement-shift analysis. |
| Site consistency (20) | Independent site metrics and ranges for AUROC, AUPRC, Brier, ECE, calibration slope/intercept. |
| Subgroup stability (10) | Demographic groups (recorded age/sex, OMOP gender, race, ethnicity); kidney index eGFR strata. Missing group shown as unknown. Adequacy thresholds and no metrics for sparse groups. |
| Transportability (15) | Frozen preprocessor and calibration; no site ID predictor or evaluation refitting. |
| Holistic performance (5) | Reports metrics, uncertainty, attrition, site range and pool degradation together. |

Official scoring, site order, suppression policies and compute are evaluator-defined; local tests do not establish compliance or any award score. Do not use local pool orders in place of an official plan.

## Fixed-artifact validation (important distinction)
Leave-one-site-out development refits are useful during methodology development, but are NOT Phase 2 evidence of a single locked model. Set aside two or more sites before model selection. Do not inspect their labels for tuning. Example on artificial data, after creating kidney_demo:
```bash
python -m rwe.modeling.cli prepare --study kidney --processed data/processed/kidney --out data/processed/kidney_fixed_demo --source synthetic --holdout-site site_c --holdout-site site_d
FOLD=data/processed/kidney_fixed_demo/fixed_pool
REG=data/processed/kidney/final_features.json
bash scripts/train_dual_gpu.sh kidney "$FOLD/train.csv" "$REG" reports/kidney_fixed_mlp synthetic
python -m rwe.modeling.cli predict --artifact reports/kidney_fixed_mlp --data "$FOLD/score.csv" --out reports/kidney_fixed_mlp/predictions.csv
python -m rwe.modeling.cli evaluate --artifact reports/kidney_fixed_mlp --labels "$FOLD/test.csv" --predictions reports/kidney_fixed_mlp/predictions.csv --pool-plan "$FOLD/pool_plan.json" --source synthetic --out reports/kidney_fixed_mlp/metrics.json
python -m rwe.modeling.cli stress --artifact reports/kidney_fixed_mlp --data "$FOLD/score.csv" --labels "$FOLD/test.csv" --source synthetic --out reports/kidney_fixed_mlp/stress.json
```
With only two held-out sites there is only one unique pooled membership and no increasing-size progression; for meaningful progressive evidence reserve at least three independent evaluation sites. This is a development simulation only, not N3C. Fixed holdout site selection and model choice must be defined before examining outcomes. Use source synthetic for synthetic data; use real-development only for actual approved data. With --holdout-site, prepare creates only the fixed pool partition; it does not export overlapping development folds. Protect fixed holdout labels with access control; use a separate approved training-only root for model selection.

## Enclave tenant recipe (roles)
In distinct authorized roots, first run the same reviewed OMOP cohort/feature logic. The score-only export reads only the features table and registry; it does not read cohort labels.
```bash
# Training tenant:
python -m rwe.modeling.cli export-tenant --study kidney --role train --processed /tenant/processed/kidney --out /tenant/train.csv
# Use fit once on that training tenant and lock artifact directory.
# Evaluation tenant, no fitting:
python -m rwe.modeling.cli export-tenant --study kidney --role score --processed /tenant/processed/kidney --out /tenant/score.csv
python -m rwe.modeling.cli predict --artifact /locked/model --data /tenant/score.csv --out /tenant/predictions.csv
# Evaluator only, after scoring:
python -m rwe.modeling.cli export-tenant --study kidney --role labels --processed /tenant/processed/kidney --out /tenant/labels.csv
python -m rwe.modeling.cli evaluate --artifact /locked/model --labels /tenant/labels.csv --predictions /tenant/predictions.csv --source enclave-evaluation --out /tenant/metrics.json
```
These paths illustrate the interface, not an actual N3C deployment. Data partition isolation, cross-site duplicate patients, access control and permitted exports are the custodian's responsibility; application flags are not a security boundary. Score all index-eligible patients; exclude those without ascertainable labels only when computing supervised metrics. The evaluator must supply its official pool order/tenant configuration (for local ordered pooled testing, JSON has key sequences: a list of permutations of all evaluation sites).

## Changes requiring explicit scientific review
- Kidney AKI exclusion now uses only AKI diagnoses on or before the eGFR measurement within the configured 30-day lookback; future diagnoses cannot retrospectively move the prediction index. Unknown recorded sex does not default to male in eGFR. This may reduce cohort size; report exclusions.
- Cancer minimum prior observation uses a coverage interval containing the index, when observation-period data exist. Missing recorded sex becomes missing model input.
- Follow-up uses the interval containing index rather than a disconnected later interval; event dates after known observation end or death do not count. Death without recorded event within horizon is a competing non-event; same-day death/event ordering is unknown. This does not solve informative censoring; full survival / competing-risk sensitivity analysis remains needed. Outcome definition inherited from original project (two qualifying eGFR measurements at least 90 days apart, not necessarily no intervening recovery) needs nephrology review.
- Missing and unknown units are not assumed to be target units. For sites supplying only OMOP unit concept IDs, configure per-analyte unit_concept_ids mappings after vocabulary review. Conflicts are excluded. The supplied starter code sets must be verified; never fabricate mappings. Absence of diagnosis/drug recording may be mistaken for true negative, a residual limitation.
- Real N3C validation and internal clinical evidence not performed here, and no model trained on patient data. Local CPU smoke and in-memory synthetic OMOP cohort checks are technical tests only. Target GPUs, Parquet/full file ingest, full pytest suite and Docker execution not tested here.

## Local checks
```bash
PYTHONPATH=src python scripts/check_challenge_alignment.py
PYTHONPATH=src python scripts/smoke_modeling.py
python -m compileall -q src/rwe
```
