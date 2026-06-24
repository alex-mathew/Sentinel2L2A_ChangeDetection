# Sentinel2L2A Change Detection Repository

This README explains
- what each folder/file is for
- where to change configuration settings
- how to run the pipeline from terminal and notebook
- where to find outputs and supporting artifacts

For method details and interpretation, see:
- `results/report.md`

## Repository Purpose

This project runs a change-detection workflow pipeline over two Sentinel2 imagery of same aoi for two different dates and produces:
- raster outputs (`change_map.tif`, `change_binary.tif`)
- vectorized outputs in SQLite (`change_features.sqlite`)
- visualization outputs (`change_detection_overview.png`)
- stage-level diagnostic artifacts

## Top-Level Structure (What You Need)

- `src/`
- Main pipeline implementation.
- Use this if you want to change behavior or understand internals.

- `data/`
- Input imagery folders.
- Expected two date folders (for example `sentinel2_20230812`, `sentinel2_20230902`) containing RGB bands.

- `notebooks/`
- Interactive workflow.
- Main notebook: `notebooks/sentinel2l2a_cd_pipeline.ipynb`.

- `outputs/`
- Generated artifacts from pipeline and benchmark runs.
- Includes final rasters, SQLite DB, stage TIFFs, previews, and benchmark outputs.

- `results/`
- Reporting artifacts.
- Main report: `results/report.md`.

- `doc_utils_src/`
- Optional helper scripts for benchmarking, previews, and report support.
- Not required for a standard pipeline run.

- `aoi.geojson`
- AOI reference geometry.

- `requirements.txt`
- Python dependency list.

## Important Files (`src/`)

- `src/config.py`
- Main configuration settings for pipeline behavior.

- `src/pipeline.py`
- Main CLI entrypoint (`python -m src.pipeline`).
- Runs the end-to-end pipeline.

- `src/stage01_preprocess.py` ... `src/stage11_visualization.py`
- Stage modules used internally by the pipeline.

- `src/utils.py`
- Shared helpers for IO, validation, and exports.

- `src/example_change_detection.py`
- Provided example algorithm used as one available decision mode.

## Configuration: Where to Change Settings

All pipeline settings are centralized in:
- `src/config.py`

Commonly tuned settings:
- Decision behavior: `DecisionConfig`
- Postprocessing cleanup: `PostprocessConfig`
- Vector feature filtering/storage: `VectorizationConfig`
- Texture extraction behavior: `TextureConfig`

You can configure behavior by:
1. editing defaults in `src/config.py`, or
2. selecting a decision mode in CLI (`--mode`), or
3. creating `PipelineConfig` directly in notebook/script code.

## How to Run (Terminal / CLI)

From repository root:

```bash
python -m src.pipeline \
  --t1-folder "data/sentinel2_20230812" \
  --t2-folder "data/sentinel2_20230902" \
  --output-dir "outputs" \
  --mode isolation_forest
```

Available decision modes include:
- `example_change_detection` (provided baseline algorithm from the assignment)
- `isolation_forest`

## How to Run (Notebook)

Use:
- `notebooks/sentinel2l2a_cd_pipeline.ipynb`

Notebook workflow:
1. Set paths/config in notebook cells.
2. Run pipeline stages or end-to-end execution.
3. Inspect intermediate stage outputs.
4. Review final artifacts in `outputs/`.

## About the Provided Notebook

`notebooks/sentinel2l2a_cd_pipeline.ipynb` is the primary interactive entry point.

It is intended for:
- step-by-step inspection
- fast parameter experimentation
- visual sanity checks of intermediate outputs

Use CLI runs for reproducible batch execution; use notebook runs for interactive analysis.

## Optional Utility Scripts (`doc_utils_src/`)

These are optional support scripts and are not needed for normal end-to-end pipeline runs.

- `doc_utils_src/benchmark_methods.py`
- Runs `example_change_detection` and `isolation_forest`, and writes benchmark summary under `outputs/method_benchmark/`.

- `doc_utils_src/make_*.py`
- Generates report-friendly preview PNGs from output TIFFs.

- `doc_utils_src/inspect_geom_db.py`
- Quick inspection of SQLite schema/sample geometry fields.

- `doc_utils_src/top10_polygon_stats.py`
- Helper analysis for largest polygon interpretation in reporting.

## Output Artifact Locations

Primary run artifacts:
- `outputs/change_map.tif`
- `outputs/change_binary.tif`
- `outputs/change_features.sqlite`
- `outputs/change_detection_overview.png`
- `outputs/run_summary.json`

Stage exports and previews:
- `outputs/stage_tiffs/`
- `outputs/previews/`

Benchmark artifacts:
- `outputs/method_benchmark/`

## Environment Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Tips

- First-time run: install dependencies, run CLI once, then check `outputs/`.
- If you prefer interactive work, start with `notebooks/sentinel2l2a_cd_pipeline.ipynb`.
- If a run fails, verify input folder names and that each date folder has RGB band files.
- Use `results/report.md` for method narrative and interpretation details.
