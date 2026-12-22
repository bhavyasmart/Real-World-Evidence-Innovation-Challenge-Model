# V5 — [Start the local training studio](START_HERE.md)

# V4 — [Public studies, data licenses and commands](PUBLIC_STUDIES.md)

# RWE V3 research platform

**Start here:** [V3 end-to-end guide](docs/V3_PLATFORM.md) — scalable synthetic data, dual-GPU residual training, aggregate dashboard, and sealed evaluation. [Challenge alignment](docs/CHALLENGE_ALIGNMENT.md) and V2 workflow details follow.

# RWE data pipeline (kidney + cancer studies)

Offline, OMOP-based data pipeline for the NIH Real-World Evidence Innovation Challenge. It does the **data part only**:
read any kind of source -> validate and harmonise -> build the study cohort and features -> audit features across
sites -> stress-test with simulated site shifts -> fixed splits -> manifest. The clinical training and validation layer is now available; see [training guide](docs/TRAINING.md).

Two studies share everything except the cohort/feature logic:

| Study | Question | Index | Outcome | Config |
| --- | --- | --- | --- | --- |
| `kidney` | CKD 3-4: sustained 40% eGFR fall or kidney failure | 2nd eGFR 15-59, >=90 d apart | 24 months | `configs/studies/kidney.yaml` |
| `cancer` | Breast cancer, new systemic therapy: ED visit / admission | first systemic treatment of a new course | 30 days (days 1-30) | `configs/studies/cancer.yaml` |

## Clinical modeling (challenge-aligned revision)

See [docs/CHALLENGE_ALIGNMENT.md](docs/CHALLENGE_ALIGNMENT.md) for traceability to the judging rubric and [docs/TRAINING.md](docs/TRAINING.md) for installation, dual RTX 5070 Ti DDP commands, CPU baseline, and limitations. The original kidney pathology package is preserved separately.

## Quick start
```bash
pip install -r requirements.txt
make test                       # 40 tests
make demo STUDY=kidney          # synthetic data -> full pipeline
make demo STUDY=cancer
python -m rwe.cli inspect path/to/any/file_or_folder    # what does the pipeline see in this data?
```
Tested with Python 3.12, pandas 3.0.6, numpy 2.5.4, pyarrow 26.0.1. The Dockerfile has not been built in this environment.

## Using real data
1. `python -m rwe.cli inspect <path>` to check detection.
2. Copy `configs/sources.example.yaml` to `configs/sources.yaml`; one entry per site/source.
3. `python -m rwe.cli --study cancer run --sources configs/sources.yaml --simulate`

Accepted input: folders (partitioned files are concatenated), zip, CSV/TSV/pipe/semicolon (+`.gz`), Parquet, Feather,
JSON, JSONL/NDJSON, Excel (sheet = table), SQLite, SAS/Stata, and **FHIR** bundles / NDJSON (Patient, Observation, Condition,
MedicationRequest/Statement, Procedure, Encounter). OMOP tables are recognised by file/sheet name or column signature. Non-OMOP files
are adapted with `table_map`, `column_map` and `value_map` in the sources file (e.g. a long lab sheet with `test_name`).
Unrecognised tables are reported, never silently dropped.

## Stages and where the output goes
| Stage | Code | Output |
| --- | --- | --- |
| Ingest, type-check, reject bad rows, unit conversion, plausibility, de-duplicate, namespace `person_id` | `ingest/`, `validate/`, `transform/` | `data/staging/<study>/omop/<site>/*.parquet`, `rejects/`, `reports/ingest/<site>.json` |
| Cohort with attrition table | `studies/<study>/cohort.py` | `data/processed/<study>/cohort.parquet`, `reports/<study>/attrition.csv` |
| Features (+ missing flags), sensitivity-only features, subgroup table | `studies/<study>/features.py` | `features`, `sensitivity`, `subgroups` parquet |
| Feature audit -> final feature list | `audit/` | `audit_per_site.csv`, `audit_summary.csv`, `final_features.json`, `site_summary.csv` |
| Leave-site-out folds + temporal split | `split/` | `splits.json`, `splits.parquet` |
| Model-ready table (final features only, no outcome-derived columns) | `pipeline.py` | `model_table.parquet` |
| Simulated site shifts (kept separate, labelled) | `sim/` | `*_simulated.*`, `SIMULATION_LABEL_simulated.json` |
| Manifest: config hash, input and output SHA-256, library versions, seed | `pipeline.py` | `reports/<study>/manifest.json` |

## Design rules built in
- **Everything study-specific is in YAML** (cohort rules, concept sets, units, plausible ranges, audit thresholds).
- **No leakage by construction**: look-back windows are computed in one place (`studies/common.py:in_window`); the cancer study uses
  strictly-before-index data except the regimen started on the index date. A test deletes all post-index records and requires identical features.
- **Nothing is fitted here.** Missing values stay missing (with `_missing` flags); imputation, scaling and calibration must be learned on training data only, in the modelling layer.
- **Audit decides the feature list** (>=40% available at a majority of sites), not the modeller.
- **Simulated sites are never mixed with real ones**, and every output is labelled.
- **Offline**: no network calls anywhere in `src/`.

## Things you must do before trusting a real run
1. **Verify every concept id** in `configs/concept_sets.yaml`, `measurements.yaml` and `crosswalk.yaml` against the OMOP vocabulary (Athena). They are a starter set written from memory, not checked. Wrong ids silently give an empty or wrong cohort. If you ingest `concept_ancestor`, descendants are expanded automatically.
2. **Clinical review of the cohort definitions** (cancer: needs oncology review; kidney: nephrology). The cancer outcome is all-cause acute care, not "unplanned".
3. Confirm unit strings that actually occur in your sites (`reports/ingest/<site>.json` lists `units_seen`; unknown units are removed and counted, not guessed).

## Known limitations / not done yet
- Cancer: first systemic course per patient only; no biomarkers/stage/subtype features yet (needs the oncology extension or site-specific mapping); outside-system acute care cannot be seen.
- Kidney: urine-dipstick fallback for UACR and the competing-risk (death) analysis are flagged but not built; the 40% decline and kidney-failure confirmation both need to fall inside the 24-month window.
- Kidney eGFR exclusion uses only AKI known on or before the measurement date. The changed rule must be clinically reviewed. Unknown sex does not receive an assumed CKD-EPI coefficient.
- Synthetic data only proves the plumbing. Its numbers have no clinical meaning.
- Single-process pandas; fine for site extracts in the 10^6-row range, would need chunking/Polars/DuckDB beyond that.
- Added: clinical prediction models, train-only calibration, held-site validation, and a separate modeling container template. The Phase 1 PDF, clinical evidence, and official enclave integration are still pending.

## Layout
```
configs/      pipeline.yaml  studies/{kidney,cancer}.yaml  concept_sets.yaml  measurements.yaml  crosswalk.yaml  sources.example.yaml
src/rwe/      ingest/ validate/ transform/ studies/{common,kidney,cancer}/ audit/ sim/ split/ synthetic/ pipeline.py cli.py
tests/        formats, FHIR, units, validation, end-to-end for both studies, leakage guard
```
