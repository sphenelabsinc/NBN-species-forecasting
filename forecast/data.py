"""Load the env grids and species records into aligned arrays.

Conventions (checked against code/env-data-processing.R):
- `gridden_env_{Y}.csv` holds climate/land use for year Y (its `env_year` column says Y-1;
  that label is off by one). Labels for year t are paired with file t-1.
- Cells: the 5 km grid, keeping cells that have a Region. `grid_id` is a 1-based
  row-major index on a 132-column raster starting in the south-west, so the 8 neighbours
  of a cell are id +/- 1, +/- 131, +/- 132, +/- 133 (guarded at the column edges).
- Only `Year` and `grid_id` are read from the processed species files; environment
  values always come from the grids, so both sources share one set of column names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import SPECIES_REGIONS

GRID_NCOL = 132
LFS_HEADER = b"version https://git-lfs"

CLIMATE = ["groundfrost", "hurs", "pv", "rainfall", "sun", "tasmax", "tasmin"]
LANDUSE = ["anthrop_lu", "nature_lu"]
TERRAIN = ["mean_elevation", "elevation_range"]
NON_PREDICTORS = {"grid_id", "region", "longitude_wgs84", "latitude_wgs84", "env_year"}


def clean_name(col: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower()


def check_real_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    with open(path, "rb") as f:
        if f.read(len(LFS_HEADER)) == LFS_HEADER:
            raise RuntimeError(
                f"{path} is a Git LFS pointer, not data. Run `git lfs install && git lfs pull`, "
                "or point data_dir / NBN_DATA_DIR at a folder holding the real files."
            )


@dataclass
class Dataset:
    cells: pd.DataFrame                 # index 0..C-1: grid_id, region, lon, lat
    env: dict[int, pd.DataFrame]        # file year -> predictors (clean names), rows aligned to cells
    soil_cols: list[str]
    species: list[str]
    target_region: dict[str, str]
    counts: np.ndarray                  # [S, C, Y] int32 records per species, cell, year
    year0: int                          # year of counts[..., 0]
    neighbours: sparse.csr_matrix       # C x C, 1 where cells are 8-neighbours

    @property
    def n_years(self) -> int:
        return self.counts.shape[2]

    def year_index(self, year: int) -> int:
        return year - self.year0


def _load_env(env_dir: Path) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], list[str]]:
    files = sorted(env_dir.glob("gridden_env_*.csv"))
    if not files:
        raise FileNotFoundError(f"No gridden_env_*.csv files in {env_dir}")
    env, cells = {}, None
    for f in files:
        check_real_file(f)
        year = int(re.search(r"(\d{4})", f.name).group(1))
        df = pd.read_csv(f)
        df.columns = [clean_name(c) for c in df.columns]
        df = df[df["region"].notna()].set_index("grid_id").sort_index()
        if cells is None:
            cells = (
                df[["region", "longitude_wgs84", "latitude_wgs84"]]
                .rename(columns={"longitude_wgs84": "lon", "latitude_wgs84": "lat"})
                .reset_index()
            )
        elif not np.array_equal(df.index.values, cells["grid_id"].values):
            raise ValueError(f"{f.name} has a different set of cells from the other env grids")
        env[year] = df[[c for c in df.columns if c not in NON_PREDICTORS]].reset_index(drop=True).astype("float32")
    first = env[min(env)]
    soil = [c for c in first.columns if c not in CLIMATE + LANDUSE + TERRAIN]
    return cells, env, soil


def _neighbours(grid_ids: np.ndarray) -> sparse.csr_matrix:
    pos = {g: i for i, g in enumerate(grid_ids)}
    col = (grid_ids - 1) % GRID_NCOL
    rows, cols = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            ok_col = (col + dc >= 0) & (col + dc < GRID_NCOL)
            nid = grid_ids + dr * GRID_NCOL + dc
            for i in np.flatnonzero(ok_col):
                j = pos.get(nid[i])
                if j is not None:
                    rows.append(i)
                    cols.append(j)
    n = len(grid_ids)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))


def load_dataset(data_dir: str | Path, last_label_year: int) -> Dataset:
    """Load all nine species (effort features pool them even when a run models fewer)."""
    data_dir = Path(data_dir)
    species = list(SPECIES_REGIONS)
    cells, env, soil = _load_env(data_dir / "env_predictors" / "gridded")
    year0 = min(env)
    n_years = last_label_year - year0 + 1
    cell_index = pd.Index(cells["grid_id"].values)

    counts = np.zeros((len(species), len(cells), n_years), dtype=np.int32)
    for s, sp in enumerate(species):
        path = data_dir / "NBN-atlas" / "species" / sp / f"{sp.lower()}_processed.csv"
        check_real_file(path)
        occ = pd.read_csv(path, usecols=["Year", "grid_id"]).dropna()
        ci = cell_index.get_indexer(occ["grid_id"].astype(int))
        yi = occ["Year"].astype(int).values - year0
        keep = (ci >= 0) & (yi >= 0) & (yi < n_years)
        np.add.at(counts[s], (ci[keep], yi[keep]), 1)

    return Dataset(
        cells=cells,
        env=env,
        soil_cols=soil,
        species=list(species),
        target_region={sp: SPECIES_REGIONS[sp] for sp in species},
        counts=counts,
        year0=year0,
        neighbours=_neighbours(cells["grid_id"].values),
    )


def load_cells(data_dir: str | Path) -> pd.DataFrame:
    """Just the grid cells (grid_id, region, lon, lat, row, col), from one env file. Fast."""
    env_dir = Path(data_dir) / "env_predictors" / "gridded"
    f = sorted(env_dir.glob("gridden_env_*.csv"))[-1]
    check_real_file(f)
    df = pd.read_csv(f, usecols=["grid_id", "Region", "Longitude..WGS84.", "Latitude..WGS84."])
    df = df[df["Region"].notna()].rename(columns={
        "Region": "region", "Longitude..WGS84.": "lon", "Latitude..WGS84.": "lat"})
    df = df.sort_values("grid_id").reset_index(drop=True)
    df["col"] = (df["grid_id"] - 1) % GRID_NCOL
    df["row"] = (df["grid_id"] - 1) // GRID_NCOL      # 0 = southernmost row
    return df
