# Model improvements: tuning, recency, detection, model mix, averaging, calibration

Six ideas for improving `hgb_taxeff` (one gradient-boosting model shared by all nine species),
each tested so that the score on every year uses only data from earlier years. Run them all with

    NBN_DATA_DIR=... code/improve_models.sh

Scores are the contest score: binomial deviance summed over a species' target cells, averaged
over the nine species (lower is better). 2021–2023 are the years the feature search and the
tuning chose on; 2024–2025 were never used to choose anything and are the honest comparison.

## Result

| Run | What it is | 2021–23 | 2024–25 | 2021–25 |
|---|---|---|---|---|
| `bm_hgb` | the shared model, `hgb_taxeff` | 284.85 | 276.51 | 281.51 |
| `bm_hgb_recency` | + recent training years weighted more (half-life 8 years) | 283.67 | 275.98 | 280.59 |
| `bm_hgb_detect` | split into "group recorded" × "species recorded if so" | 281.43 | 277.58 | 279.89 |
| `bm_hgb_mixed3` | own models for Jersey tiger, Otter, Red squirrel | 278.72 | 275.25 | 277.33 |
| `bm_hgb_t15` | best tuning trial | 282.25 | 277.42 | 280.32 |
| `bm_lgbm` | LightGBM, same features | 283.36 | 277.86 | 281.16 |
| `bm_rf` | random forest, one per species | 287.83 | 277.73 | 283.79 |
| `blend_calibrate` | `bm_hgb` + calibration (slope) | 286.02 | 277.07 | 282.44 |
| **`blend_all`** | **per-species weighted average of the seven runs above (`bm_hgb` to `bm_rf`)** | **277.90** | **273.88** | **276.29** |

`blend_all` is the best on both periods. On 2024–2025 it beats `hgb_taxeff` for eight of the nine
species; Pipistrelle is 2.1 worse (707.0 vs 704.9). Its submission files are in
`outputs/runs/blend_all/submission/` and are copied to `submission/` as the contest entry.

## 1. Calibration — does not help

`forecast/blend.py` can rescale each species' log-odds, p = sigmoid(a·z + b), fitted on the
three years before the year scored, with a penalty pulling a towards 1 and b towards 0. It also
picks the clip floor (1e-4 … 1e-2) the same way.

On every model and blend it made the score worse (`outputs/runs/*/variants.csv`): on `bm_hgb`
from 276.5 to 277.1 (slope only) or 278.6 (slope and level) on 2024–2025. The share of cells
recorded jumps from year to year (Otter: 102 recorded cells in 2022 against about 40 expected),
so a correction learnt from recent years does not carry over to the next. The model's own
probabilities are already about right on average. The clip floor makes no difference: models
rarely predict below 0.001 for cells that then get a record.

## 2. Tuning — no gain on its own

`python -m forecast tune -c configs/tune_hgb.yaml` (`forecast/tune.py`) tried 24 random settings
of learning rate, trees, leaves, leaf size, L2, features per split and recency half-life. The
best on 2021–2023 (trial 15: learning rate 0.03, 800 trees, leaves of at least 200 rows, 30% of
features per split, half-life 20 years) improved those years from 284.87 to 282.26 but was worse
on 2024–2025 (277.48 against 276.61), so the defaults were kept (`outputs/tuning/tune_hgb/`).
Large trees with small leaves and no L2 were clearly worse (313). The trial is still useful as
a blend member.

## 3. Averaging models — the main gain

`python -m forecast blend -c configs/blend_all.yaml`. Each member run is backtested from 2018,
so each scored year from 2021 has three earlier years of out-of-sample predictions. For each
species and year the weights on the members' log-odds are chosen on those three years
(convex weights, steps of 0.1), then applied. An equal-weight average scores 274.3 on
2024–2025, close to the fitted weights (273.9); most of the gain is from averaging itself.
Weights for 2026 are in `outputs/runs/blend_all/blend_params.csv`: the random forest gets weight
in six species, the mixed run in Otter (all of it), Jersey tiger and Red squirrel, the recency
run in Puffin, eagle and Adder.

## 4. Own models for three species

`configs/hgb_mixed3.yaml`: the shared model, with Jersey tiger, Otter and Red squirrel on their
own models and feature sets from the second feature search (`docs/feature_selection.md`). The
best single run: 275.25 on 2024–2025.

## 5. Recency weighting — small, consistent gain

`model.recency_half_life: 8` weights a training year 8 years older than the last one half as
much. Better than the unweighted model in every period (2018–20, 2021–23, 2024–25), by about
0.5–1. Shorter half-lives (5 years) were worse in the tuning trials.

## 6. Detection model — mixed

`model.detection: taxeff` fits P(recorded) = P(any record of the species' taxon group in the
cell that year) × P(species recorded | group recorded). The first part is where people record
bats, mammals, moths and so on; the second is the species given that someone looked. It used
the same model and features for both parts. Better on 2021–2023 (281.4 against 284.9), worse on
2024–2025 (277.6 against 276.5), and it adds diversity to the blend. A full occupancy–detection
model (repeat visits, detection probability per visit) needs visit-level data and was not
attempted.

## Not tried

GANs: a GAN generates samples; this task needs calibrated probabilities from a table of
features, where gradient boosting is the usual best choice and synthetic presences would bias
the probabilities that the score judges.
