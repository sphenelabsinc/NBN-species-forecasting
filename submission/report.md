---
output:
  pdf_document: default
  html_document: default
---
# SPHERE-PPL Forecasting Contest – NBN Atlas Species Occurrence Forecasting

**Authors:** Emma Hsueh, Yu-Ting Lin  
**Date:** December 2026

## Introduction

We forecast the probability that each of the nine species is recorded in each cell of its target region in 2026. Gradient-boosted trees learn from past records, recording effort, neighbouring records and environment; eight model variants are averaged per species. In backtests on 2021–2025 our mean binomial deviance is 276.2, against 401.7 for a prevalence baseline (31% lower).

## 1. Load Data

We load the organisers' processed NBN Atlas files for all nine species, their gridded climate, land use, terrain and soil, and extra covariates: NBN Atlas record counts per taxon group, river length (OS Open Rivers), land cover (OS Open Zoomstack) and distinct recorders per cell (`extra_data/SOURCES.md`). We also rebuilt every species from the raw downloads without the 100-record cap.

```python
ds = load_dataset(data_dir, last_label_year=2025, resolution=5)  # 10 for Osprey, Adder
```

## 2. Prepare Occurrence Data

Records are assigned to the contest grid (`uk_grid_5km.gpkg`; 762 South East target cells). Following issue #2, Osprey (Scotland, 907 cells) and Adder (South East, 227 cells) use 10 km cells: 2 × 2 blocks of contest cells from the grid's south-west corner, built from the rebuilt files so records placed only to a 10 km square stay. Their forecast files give our `cell_10km` id and its contest cells (`grid_ids_5km`).

## 3. Construction of Presence and Absence Data

Unlike the example, we use no pseudo-absences, because the contest scores every cell. A cell-year is 1 if the species has at least one record there that year, otherwise 0 ("not recorded", not "absent"). Features for year *t* use data up to *t*−1 only (checked by scrambling year-*t* data), with the environment of year *t*−1 (`gridden_env_2025.csv` for 2026):

- **History:** the species' own records in the cell (lags, recent-window fractions, years since last record).
- **Spatial:** share of neighbouring cells recorded; distance to the nearest recent record.
- **Effort:** records of all species, and of the species' taxon group, in and around the cell; distinct recorders.
- **Environment:** climate, land use, terrain, soil, river length, land cover.
- **Region and species:** regional prevalence last year; a species indicator.

Percentage changes below are means over species of each species' change, with 95% intervals from a bootstrap over 50 km blocks. In an ablation study, spatial features gave the largest gain (−10% deviance) and environment a smaller one (−3%). Adding the temporal block made forecasts worse (+5%); regional prevalence within it helps (removing it: +2.1%), so the year-trend and climate-change groups were left out.

## 4. Model Training

Models train on all UK cells for label years 2000 to *T*−1, including the target region's past, because the task is forecasting the next year in that region. The core model is one gradient-boosting classifier for the 5 km species and one for the 10 km species:

```python
HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                               l2_regularization=1.0, early_stopping=False, random_state=42)
```

Seven variants: (1) recent years weighted more; (2) P(taxon group recorded) × P(species recorded | group recorded); (3) per-species feature sets from a greedy add/drop search over feature groups on 2021–2023, kept with their own model only for Jersey tiger, Otter and Red squirrel, where this beat the shared model on both 2021–2023 and 2024–2025; (4) tuned; (5) LightGBM; (6) a random forest per species; (7) trained on the uncapped records. The submission is a per-species weighted average of the eight models' log-odds, with weights chosen on the three previous years' out-of-sample predictions (2023–2025 for 2026). This is steadier than picking one model per species (277.5). Probabilities are clipped at 10⁻⁴.

## 5. Model Validation

For each year *T* from 2021 to 2025, models train up to *T*−1 and predict every target cell in *T*. Binomial deviance is summed over target cells, averaged over years, then equally over species. Some model choices also looked at 2024–2025, so these years are a validation set, not a test: a nested walk-forward check shows this overstates skill by about 3%.

**Table 1.** Mean binomial deviance per year, 2021–2025 (lower is better). *Persistence* uses only the species' own past records.

| Species (region, grid) | Prevalence | Persistence | Core HGB | **Submitted blend** | Reduction vs prevalence |
|---|---|---|---|---|---|
| Jersey tiger (South East, 5 km) | 261.3 | 155.6 | 140.2 | **131.5** | 50% |
| Puffin (South East, 5 km) | 4.3 | 5.8 | 4.4 | **4.5** | −6% |
| White-tailed eagle (South East, 5 km) | 151.7 | 147.2 | 105.8 | **105.8** | 30% |
| Otter (South East, 5 km) | 414.3 | 342.1 | 335.2 | **317.2** | 23% |
| Osprey (Scotland, 10 km) | 890.9 | 540.3 | 537.6 | **533.5** | 40% |
| Common pipistrelle (South East, 5 km) | 872.9 | 802.9 | 748.4 | **740.9** | 15% |
| Red squirrel (South East, 5 km) | 157.5 | 50.1 | 49.4 | **47.2** | 70% |
| Great crested newt (South East, 5 km) | 596.4 | 505.9 | 488.7 | **482.0** | 19% |
| Adder (South East, 10 km) | 265.7 | 126.7 | 124.0 | **122.8** | 54% |
| **Mean (9 species)** | 401.7 | 297.4 | 281.5 | **276.2** | 31% |

The largest gains are for Red squirrel, Adder and Jersey tiger. On 2024–2025 alone: blend 273.7, core HGB 276.5, prevalence 396.6. The blend is not measurably better than our best single run, variant 3 (277.3): +0.6%, interval −1.4% to +5.2%.

![Figure 1](figures/skill_by_species.png)

**Figure 1.** Deviance reduction against prevalence per species, 2021–2025. The title averages per-species reductions (33%); Table 1 compares 9-species means (31%).

## 6. 2026 Forecast and Limitations

The forecasts follow recent records, e.g. Red squirrel on the Isle of Wight, Jersey tiger around Reading and Adder in the New Forest.

![Figure 2](figures/map_blend_all_forecast.png)

**Figure 2.** Submitted 2026 forecast: probability of at least one record per cell; each panel has its own colour scale.

- **Records, not occupancy:** a change in survey effort in 2026 moves the truth without any change in the species.
- **Puffin:** almost no South East records, so no model beats a constant.
- **Lag and cap:** 2026 records are still arriving, and whether the organisers' 100-record cap covers 2026 alone or earlier years too is unconfirmed.

## 7. Reproducibility

```bash
python code/process_species_v2.py      # uncapped records
bash code/improve_models.sh            # eight models and blend_all
cp outputs/runs/blend_all/submission/*.csv submission/
python code/make_report_assets.py      # Table 1, figures
```
