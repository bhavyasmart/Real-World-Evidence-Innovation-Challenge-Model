# V4 public diagnostic benchmarks
Run from the extracted project with your activated V3 environment. All three CSV snapshots are bundled. No network is needed for analysis.

    python -m pip install -e . --no-deps
    python scripts/public_benchmarks.py --out runs/public_reproduction
    python -m rwe.dashboard serve --directory public_results/pediatrics/dashboard --port 8501

Use a fresh output directory each time. Use --study kidney, --study cancer or --study pediatrics for an individual run. If a CSV is missing, --fetch retrieves the exact checksum-matched snapshot from UCI. For the precomputed dashboards open public_results/<study>/dashboard/index.html. Fold-level statistics are in metrics.json. Select only one priority area per challenge entry.

## Data attribution and use
Original tabular UCI snapshots in public_data, unchanged. CSV retrieval pattern https://archive.ics.uci.edu/static/public/{id}/data.csv. SHA256SUMS records the versions. Study-specific numerical feature selection, label cleanup, cohort restriction, model fitting and aggregate reports are new analyses. No endorsement implied.

* 336 — Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). Chronic Kidney Disease. UCI. https://doi.org/10.24432/C5G020
* 17 — Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI. https://doi.org/10.24432/C5DW2B
Both under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
* 938 — Marcinkevics, R., et al. (2023). Regensburg Pediatric Appendicitis. https://doi.org/10.5281/zenodo.7669442 via https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis . CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/ per https://api.datacite.org/dois/10.5281/zenodo.7669442 . Keep pediatric materials for noncommercial research. Confirm permissions before prize submission or commercial use. Exclude public_data and public_results from enclave packages.

## Interpretation
These three independent classification experiments use five stratified folds grouped by identical predictor vectors, seed 42. Patient-level linkage across distinct records is unavailable. Fit medians, scaling, missing indicators and logistic coefficients separately inside each training fold. Predictions use a fixed 0.5 research threshold and no additional calibration. Refit on all eligible rows only after out-of-fold estimates. No fabricated hospital IDs or synthetic augmentation. Each public dashboard represents one source. Pooled and stress tabs are unused. No estimates of external transportability.

Kidney uses 14 numeric variables and recorded CKD status. Creatinine and other diagnostic inputs may overlap label ascertainment. Cancer uses 30 cytology features without the ID. Neither cross-sectional experiment measures the existing V3 longitudinal outcomes. High internal discrimination may reflect diagnostic incorporation, selection and missingness patterns. Do not transfer coefficients to V3.

Pediatrics uses a proposed suspected-appendicitis diagnostic task with age under 18 and known label. Seven inputs are age, BMI, CRP, red cell count, hemoglobin, RDW and platelet count. No management, severity, length of stay, clinician impression, composite scores or imaging. Labels partly depend on clinical scoring and ultrasound in conservatively managed patients. Measurement timing and independent ascertainment require review. This is a separate tabular benchmark. A pediatric OMOP cohort, cross-site validation and official tenant integration remain outstanding.
