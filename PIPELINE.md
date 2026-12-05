# Forecast pipeline

Records + env grids → features for every (species, 5 km cell, year) → model → rolling backtest → 2026 forecast → submission CSVs.

## Setup

```bash
git lfs install && git lfs pull          # data/ holds LFS pointers until you do this
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt
```

You can also point at a copy of the data elsewhere with `--data-dir` or `NBN_DATA_DIR`.

## Run

```bash
.venv/bin/python -m forecast run -c configs/hgb_pooled.yaml           # backtest + forecast
.venv/bin/python -m forecast run -c configs/hgb_pooled.yaml --publish # also copy CSVs into submission/
.venv/bin/python -m forecast compare outputs/runs/*                   # compare runs side by side
.venv/bin/python -m forecast list-features -c configs/hgb_pooled.yaml # see selected features
```

Each run writes to `outputs/runs/<run_name>/`:

- `config.yaml`: the resolved config
- `features.txt`: the features used
- `backtest_scores.csv`, `backtest_summary.csv`, `backtest_predictions.csv`
- `forecast_2026.csv`
- `submission/`: one CSV per species, in the contest template format

## Figures and dashboard

```bash
.venv/bin/python -m forecast plot        # PNGs for every run in outputs/runs -> outputs/figures/
.venv/bin/python -m forecast dashboard   # one self-contained HTML file -> outputs/dashboard.html
```

Both commands also accept specific run folders, e.g. `plot outputs/runs/hgb_pooled outputs/runs/prevalence`. `plot --map-years 2023 2025` maps other backtest years.

The PNG figures:

| File | Shows |
|---|---|
| `skill_by_species.png` | Each run's deviance reduction against the prevalence baseline |
| `skill_by_year.png` | The same reduction per backtest year, one panel per species |
| `calibration_<run>.png` | Predicted against observed rate per species |
| `map_<run>_forecast.png`, `map_<run>_2025.png` | Probability maps; the backtest maps also mark the recorded cells |
| `importance_<run>.png` | Feature importances, for tree models that save them |
| `data_target_cells_by_year.png` | Occupied target-region cells per year |

The dashboard's tabs follow the modelling steps, left to right:

- **Pipeline:** a flow diagram of the 5 km and 10 km paths. Click a step for details and the current run's settings.
- **Data › Species profile:** for one species:
  - three linked maps of the same size: records, an environment layer, and the two overlaid;
  - a year range on one slider with two handles, a single-year picker and a play button;
  - environment in recorded against other cells, with an AUC;
  - cells recorded per year, records by month, and UK records per year.
  A 5 km / 10 km switch merges each 2 × 2 block of 5 km cells for display.
- **Data › Data & bias:** a table comparing all nine species, then for one species:
  - the filtering funnel from the raw NBN download to the processed files;
  - coordinate precision by year, with a choice of uncertainty limit;
  - hotspots, and what a records-per-cell cap would remove (from `data/sampling_bias/`);
  - occupied cells against an effort proxy (cells where the other species were recorded);
  - records by dataset and year.
- **Predictors:** the latest environment layers with UK and region trends.
  - The map can show 10 km cells (the mean of each 2 × 2 block) and overlay one year's records.
  - Candidate features from the literature list the closest existing layer; click it to show that layer.
- **Results:**
  - a table of deviance by species and run (click a cell to inspect it);
  - a skill dot plot and skill by year;
  - a forecast or backtest map that can switch to per-cell deviance;
  - a calibration chart and feature importances.
- **Literature:** an index of the papers in `forecast/literature.yaml`, with search, filters and sorting. Each paper opens to a summary. Each point links to the figures it relates to, and those figures link back.

Skill comparisons need a `prevalence` run. The dashboard needs no internet connection and has no dependencies; rebuild it after new runs.

## How it scores

For each backtest year T (default 2021–2025), the model trains on label years from `train_start` to T-1. It then predicts **every cell in the species' target region** for year T. A cell counts as 1 if the species was recorded there that year, and 0 otherwise. The score is binomial deviance summed over those cells. The headline number is the mean over years per species, then the equal-weight mean across the nine species, which is what the contest uses.

Features for year t only use data up to t-1, and environment comes from `gridden_env_{t-1}.csv`.

## Swapping models

Set `model.name` to one of `prevalence`, `logistic`, `hgb`, `random_forest` or `lightgbm`. Use `model.pooled` to choose one model for all species or one per species, and `model.params` for the model's constructor arguments. To add a model, register a factory in `forecast/models.py`:

```python
@register("my_model")
def _my_model(params, seed):
    return SklearnModel(MyClassifier(**params))   # or any object with fit(X, y, meta, w) / predict(X, meta)
```

## Selecting and tweaking features

Feature groups live in `forecast/features.py`, and each column is named `<group>__<name>`:

| Group | What it holds |
|---|---|
| `climate`, `landuse`, `terrain`, `soil`, `loc` | Environment from the previous year's grid, plus the cell centroid |
| `hist` | The species' own record in the cell: lags, window fractions and counts, years since the last record |
| `nbr` | Share of the 8 neighbouring cells with records |
| `region` | Species prevalence in the cell's region and across the UK last year(s) |
| `effort` | Records of all nine species in and around the cell (a recording-effort proxy) |
| `species` | One-hot species id, for pooled models |

Choose groups with `features.groups`, then filter columns with globs in `features.include` and `features.exclude`. Window lengths and lags are set in `features.params`. To add a feature, return another column from a group function, or register a new group with `@feature_group("name")`.

## Overriding config values

Any value can be overridden from the command line:

```bash
python -m forecast run -c configs/hgb_pooled.yaml -s run_name=hgb_lr01 -s model.params.learning_rate=0.1 \
    -s 'features.exclude=["soil__*"]' --species Lutra_lutra Vipera_berus
```

All options and their defaults are in `configs/default.yaml`.
