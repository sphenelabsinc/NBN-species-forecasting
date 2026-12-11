#!/usr/bin/env bash
# Feature-group ablation (dashboard: Features tab; plan in forecast/framework.yaml on dashboard-interactive).
# Every set is scored with one hgb model per species, default settings, backtest 2021-2025, target regions,
# binomial deviance; results are appended to outputs/experiments/evaluate.csv.
# Needs NBN_DATA_DIR (or data/ pulled with git lfs) and extra_data/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
C=configs/select_hgb.yaml

L1=hist                                                    # Historical baseline
L2=$L1+nbr+range                                           # + Spatial
L3=$L2+region+trend+climchg                                # + Temporal
L4=$L3+effort+taxeff+recorders+access                      # + Detection
L5=$L4+climate+landuse+terrain+soil+landcover+rivers+coast+protected+lucchg   # + Environment
L6=$L5+loc                                                 # + Coordinates
L7=$L6+gcnsurvey                                           # + Species-specific = full set
ENV=climate+landuse+terrain+soil+landcover+rivers+coast+protected+lucchg      # environment only

# P0-1 / P0-3 / P0-4: the ladder and environment only.
$PY -m forecast evaluate -c $C --groups $L1 --groups $L2 --groups $L3 --groups $L4 --groups $L5 --groups $L6 --groups $L7 --groups $ENV

# P0-2: leave one group out of the full set (--neighbours also adds each candidate group not in it).
$PY -m forecast evaluate -c $C --groups $L7 --neighbours

# Remove one block (dashboard: Features › ablation design): the full set without each ladder block.
NOH=${L7/hist+/}                                                      # w/o History
$PY -m forecast evaluate -c $C --groups $NOH --groups ${L7/+nbr+range/} --groups ${L7/+region+trend+climchg/} \
  --groups ${L7/+effort+taxeff+recorders+access/} --groups ${L7/+$ENV/} --groups ${L7/+loc/} --groups $L6

# P1-1 / P1-2: reporting rate and lagged climate, on the full set and on history alone.
$PY -m forecast evaluate -c $C --groups $L7+rrate --groups $L7+climlag --groups $L7+rrate+climlag --groups $L1+rrate --groups ${L7/hist+/}+rrate
