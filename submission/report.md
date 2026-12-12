---
output:
  pdf_document: default
  html_document: default
---
# SPHERE-PPL Forecasting Contest – NBN Atlas Species Occurrence Forecasting

**Authors:** Emma Hsueh, Yu-Ting Lin  
**Date:** December 2026

## Introduction

We forecast, for each of the nine contest species, the probability that it is recorded in each cell of its target region in 2026. The model learns from the history of NBN records, recording effort, neighbouring records and environment, using gradient-boosted trees; seven model variants are then averaged per species. In backtests on 2021–2025 our mean binomial deviance is 276.3, 31% lower than a prevalence baseline.

## 1. Data

- **Records:** the organisers' processed NBN Atlas files. Osprey and Adder use files rebuilt from the raw downloads, which keep records only placed to a 10 km square and have no 100-record cap.
- **Grid:** the contest grid (`uk_grid_5km.gpkg`). Following issue #2, Osprey (Scotland) and Adder (South East) are modelled and scored on 10 km cells: 2 × 2 blocks of contest cells counted from the grid's south-west corner. Target regions have 762 cells at 5 km (South East), and 907 (Scotland) and 227 (South East) at 10 km.
- **Environment:** the organisers' gridded climate, land use, terrain and soil. Label year *t* uses the grid of year *t*−1, so the 2026 forecast uses `gridden_env_2025.csv`.
- **Extra covariates:** NBN Atlas record counts per taxon group (moths, birds, mammals, bats, amphibians, reptiles), river length (OS Open Rivers), land cover (OS Open Zoomstack) and distinct recorders per cell. Sources are listed in `extra_data/SOURCES.md`.

## 2. Target definition

Unlike the example pipeline, we use no pseudo-absences. A cell-year is 1 if the species has at least one record there that year, otherwise 0, exactly as the contest scores it. Models train on all UK cells for label years 2000 to *t*−1 and predict every target cell. A 0 means "not recorded", not "absent", so the model predicts where records will be made.

## 3. Features

Features for year *t* use data up to *t*−1 only (checked by scrambling year-*t* data: no feature changed):

- **History:** the species' own records in the cell (lags, recent-window fractions, years since last record).
- **Spatial:** share of neighbouring cells recorded; distance to the nearest recent record.
- **Effort:** records of all species, and of the species' taxon group, in and around the cell; distinct recorders.
- **Environment:** climate, land use, terrain, soil, river length, land cover.
- **Region and species:** regional prevalence last year; a species indicator for pooled models.

An ablation study (block bootstrap over 50 km blocks) showed that spatial features give the largest gain (−10% deviance), environment a smaller but real one (−3%), and that history alone beats environment alone by 11%.

## 4. Models

The core model is one `HistGradientBoostingClassifier` shared by the seven 5 km species, with a second one for the two 10 km species. Around it we built six variants:

1. recent training years weighted more (half-life 8 years);
2. a detection split: P(taxon group recorded in the cell) × P(species recorded | group recorded);
3. own models and feature sets for Jersey tiger, Otter and Red squirrel, chosen by a greedy per-species search over feature groups;
4. a tuned variant (random search);
5. LightGBM;
6. one random forest per species.

The submission is a per-species weighted average of the log-odds of all seven models. For each year, the weights are chosen on the three previous years' out-of-sample predictions; the 2026 weights use 2023–2025. Probabilities are clipped at 10⁻⁴.

## 5. Validation

We use a rolling-origin backtest: for each year *T* from 2021 to 2025, models train on years up to *T*−1 and predict every target cell in *T*. The score is binomial deviance summed over target cells, averaged over years, then averaged equally over species. Feature search and tuning used only 2021–2023, so 2024–2025 is a largely independent check. The exception is the choice of which three species get their own model, which also looked at 2024–2025.

**Table 1.** Mean binomial deviance per year, 2021–2025 (lower is better). *Persistence* predicts from the species' own past records only; *single HGB* is the core model.

| Species (region, grid) | Prevalence | Persistence | Single HGB | **Submitted blend** | Reduction vs prevalence |
|---|---|---|---|---|---|
| Jersey tiger (South East, 5 km) | 261.3 | 155.6 | 140.2 | **131.3** | 50% |
| Puffin (South East, 5 km) | 4.3 | 5.8 | 4.4 | **4.8** | −12% |
| White-tailed eagle (South East, 5 km) | 151.7 | 147.2 | 105.8 | **105.9** | 30% |
| Otter (South East, 5 km) | 414.3 | 342.1 | 335.2 | **317.2** | 23% |
| Osprey (Scotland, 10 km) | 890.9 | 540.3 | 537.6 | **534.1** | 40% |
| Common pipistrelle (South East, 5 km) | 872.9 | 802.9 | 748.4 | **740.4** | 15% |
| Red squirrel (South East, 5 km) | 157.5 | 50.1 | 49.4 | **47.3** | 70% |
| Great crested newt (South East, 5 km) | 596.4 | 505.9 | 488.7 | **482.6** | 19% |
| Adder (South East, 10 km) | 265.7 | 126.7 | 124.0 | **123.0** | 54% |
| **Mean (9 species)** | 401.7 | 297.4 | 281.5 | **276.3** | 31% |

On 2024–2025 alone: blend 273.9, single HGB 276.5, prevalence 396.6. The blend is not measurably better than our best single model (+0.6% deviance, 95% block-bootstrap interval −5.0% to +5.8%); its value is mainly as a guard against picking the wrong model. Calibrating probabilities on recent years made every model worse, because the share of recorded cells jumps between years.

![Figure 1](figures/skill_by_species.png)

**Figure 1.** Deviance reduction against the prevalence baseline per species, 2021–2025 (the title averages the per-species reductions).

## 6. 2026 forecast and limitations

The forecasts (Figure 2) follow the recent records: Red squirrel on the Isle of Wight, Jersey tiger around Reading in Berkshire, White-tailed eagle around the Solent, Adder in the New Forest and on the Wealden heaths.

![Figure 2](figures/map_blend_all_forecast.png)

**Figure 2.** Submitted 2026 forecast: probability of at least one record per cell. Each panel has its own colour scale.

Limitations:

- **Records, not occupancy:** forecasts include where people record. A change in survey effort in 2026 will move the truth without any change in the species.
- **Puffin:** almost no South East records, so no model beats a constant.
- **Reporting lag and cap:** 2026 records still arriving, and the 100-record cap, may make the truth differ from our training labels.

## 7. Reproducibility

Pipeline: `forecast/`, documented in `PIPELINE.md`. `code/improve_models.sh` rebuilds the models and blend; `code/make_report_assets.py` rebuilds Table 1 and the figures.
