# kidney-ai: label-free kidney tissue pattern discovery

Code for the Kidney AI Discovery Challenge approach: clean the slides, scan **all** tissue for unusual areas
(like-with-like, against other patients), measure cells only where needed, group similar changes across
patients, and try to kill every finding with noise checks before a pathologist sees it.

```
docker run --gpus all -v /slides:/slides:ro -v /results:/results kidney-ai --input /slides --output /results
```

## Pipeline (matches section 12/16 of the approach document)

| Stage | Module | What it does | Output |
|---|---|---|---|
| inventory | `io/inventory.py` | Finds **any** supported input, probes it, infers stain/patient, attaches clinical tables, locks a patient-level 20% hold-out | `inventory.parquet`, `split.json`, `unreadable_files.csv` |
| prepare | `prepare/` | Tissue mask (Otsu+morphology), 224px tiles at 0.25 µm/px, QC (blur, pen, folds, glass) | `tiles/<slide>.parquet`, `qc_previews/` |
| structures | `structures/segment.py` | Glomerulus / tubule / vessel / interstitium map at ~10x | `structures/<slide>.npz` |
| features | `features/` | Macenko stain norm, two open-licence foundation models per tile | `features/<model>/<slide>.npz` |
| scan | `scan/anomaly.py` | k-NN look-alike score within (stain, structure), neighbours **only from other patients**, Isolation Forest cross-check, DBSCAN into areas | `scan/tiles_scored.parquet`, `scan/areas.parquet` |
| cells | `cells/` | Nucleus segmentation + size/shape/colour/texture/crowding, only in unusual areas + a normal sample | `cells/<slide>.parquet` |
| normal | `normal.py` | Median/MAD normal ranges per stain x structure | `normal/reference.parquet` |
| discover | `discover.py` | Robust z-scores, area descriptions, Leiden clustering across patients, two-model agreement | `discover/*.parquet` |
| validate | `validate.py` | Scanner/stain batch AUC, damage overlap, patient dominance, resampling stability, held-out patients, known-vs-new, eGFR link | `validate/patterns_validated.parquet` |
| report | `report.py` | Heatmaps, review gallery (HTML), CSVs, plain-language descriptions | `report/` |

Every stage reads the previous stage's files and writes its own: run one alone with `--stages scan`, resume after a
crash by re-running the same command (finished slides are skipped), force a redo with `--force`.
Broken files and per-slide failures are logged (`unreadable_files.csv`, `failures.csv`) and never stop the run.

## Data it accepts

* Slides: SVS, NDPI, SCN, MRXS, VMS, VMU, BIF (OpenSlide); pyramidal/tiled TIFF (tifffile + zarr); PNG/JPG/BMP.
  Pixel size is read from the file; if missing, `data.assumed_mpp` (0.25) is used and flagged `mpp_assumed`.
* Tables (any of csv/tsv/parquet/xlsx/json), found next to the images or via `data.clinical_path`: joined on
  patient or slide id, columns get a `clin_` prefix. An `eGFR` column automatically feeds the kidney-function link.
  `data.reference_column` marks healthy reference tissue (used first for the normal reference and cut-offs).
* `slide_manifest.csv` with `slide_id` plus any of `patient_id, stain, scanner, site` overrides inferred values.
* Patient id is inferred from the file name (stain and `1of2` tokens stripped) unless `data.patient_regex` is set.

## Training pipeline

```
kidney-ai train adapter    --run /results --config my.yaml          # stain/scanner-invariant adapter on frozen backbones
kidney-ai train unet       --run /results --masks /annotations      # kidney structure U-Net (PNG masks or QuPath GeoJSON)
kidney-ai train anomaly-ae --run /results                           # extra autoencoder anomaly score on tile features
kidney-ai train normal-gmm --run /results                           # multi-look normal model for cells
kidney-ai train all        --run /results --masks /annotations
```

All training reads **discovery patients only** (hold-out patients are excluded, also from U-Net masks whose file name
starts with a hold-out patient id). Checkpoints resume automatically; metrics go to `<run>/models/*_metrics.json`.
Use the results by setting `features.adapter.<model>`, `structures.model: unet` + `structures.checkpoint`, or
`scan.ae.<model>` in the config. The plan's default is to use the foundation models as they are and only train the
adapter if first results are weak.

## What has and has not been tested

Tested here (CPU only, synthetic slides with a planted pattern, pen marks, a blur patch, two fake scanners, a TIFF + PNG mix,
a broken file): readers, inventory, QC, stain normalisation, scan, cells, normal reference, discovery, validation, report,
resume/determinism, hold-out discipline, and the torch-free GMM trainer. 15 tests (`make test`, `make test-e2e`).

**Not tested here:** everything that needs torch or model weights: the foundation-model backbones, the adapter, the U-Net and
autoencoder trainers (their tests are in `tests/test_torch.py` and skip without torch), StarDist/Cellpose, and the Docker build.
There was no GPU, no internet access to Hugging Face and no KPMP data. Expect small fixes on first real run.

## Things to confirm before relying on it

* **Hub ids, licences and gated access** in `features/backbones.py` and `scripts/download_weights.py` follow each model card as I know
  it; verify them in Stage A. UNI, CONCH and Virchow2 are blocked unless `features.allow_noncommercial: true`.
* **Structure map:** the default `heuristic` model is a classical bootstrap (nucleus density + lumen shape), good enough to run
  end to end, not good enough to report. Train the U-Net on pathologist-marked tiles (target Dice >= 0.8) or plug in Glo-In-One-v2
  (GPL: do not ship it inside the image unless the licence fits).
* **Cell model:** the default `classical` segmenter needs no weights; pick the real one with `cells.segmenter` after benchmarking
  on pathologist-checked tiles (`cells/segment.py::benchmark`, F1 >= 0.8). HoVer-Net is not wired in (weights need their own licence check).
* **QC** is built-in rules (blur is flagged only if low in absolute terms *and* relative to the slide; folds are dark pink/grey, not
  hematoxylin-blue). HistoQC is not wired in; run it separately and compare on a sample before trusting thresholds.
* All numeric cut-offs (1.5% flag rate, z > 3 on 2 measures, >= 10 patients, AUC <= 0.70, ...) are starting points in
  `configs/default.yaml`. Calibrate on the healthy reference tissue once you know which KPMP slides it is.
* Held-out discipline: the split is by patient, locked in `split.json` on first run, and a patient never moves. Hold-out tiles are
  scored against a look-alike pool made of discovery patients only, and hold-out areas are never clustered. With very few patients set
  `data.holdout_frac: 0` and expect the unseen-patient check to be reported as untested.
* A pattern's status is `candidate`, `weak` or `drop` with reasons. `candidate` means "survived the automated checks", not "real";
  the pathologist review stays the last gate.
* Scale: scoring builds one FAISS index per patient fold and group. Switches to IVF above 300k tiles per group; budget RAM for
  ~40M x 1536 features per model (about 120 GB as float16) or score group by group.

## Layout

```
src/kidney_ai/   io/ prepare/ features/ structures/ scan/ cells/ training/  pipeline.py cli.py config.py validate.py report.py ...
configs/         default.yaml  docker.yaml  smoke.yaml
tests/           test_core.py  test_end_to_end.py  test_torch.py
scripts/         download_weights.py
```
