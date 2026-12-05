"""Feature groups for the (species, cell, year) panel.

Every feature for label year t uses only information from years <= t-1, so the
backtest has no look-ahead. Each group is a function registered with @feature_group;
columns are named "<group>__<name>", which makes include/exclude globs easy.

To add a feature: add a column in an existing group, or register a new group and
list it in `features.groups` in your config.
"""
from __future__ import annotations

import fnmatch
from typing import Callable

import numpy as np
import pandas as pd

from .data import CLIMATE, LANDUSE, TERRAIN, Dataset

GroupFn = Callable[["Precomputed", int, int, dict], dict[str, np.ndarray]]
FEATURE_GROUPS: dict[str, GroupFn] = {}


def feature_group(name: str):
    def deco(fn: GroupFn) -> GroupFn:
        FEATURE_GROUPS[name] = fn
        return fn
    return deco


class Precomputed:
    """Arrays shared by all feature groups, computed once per dataset."""

    def __init__(self, ds: Dataset, cap: int):
        self.ds = ds
        occ = ds.counts > 0                                   # [S, C, Y]
        self.occ = occ
        S, C, Y = occ.shape
        zeros = np.zeros((S, C, 1), dtype=np.int32)
        # cs[..., k] = sum over years [0, k); windows ending before year index i are cs[i] - cs[i-w].
        self.occ_cs = np.concatenate([zeros, occ.cumsum(2, dtype=np.int32)], axis=2)
        self.cnt_cs = np.concatenate([zeros, ds.counts.cumsum(2, dtype=np.int32)], axis=2)
        effort = ds.counts.sum(0)                             # [C, Y] records of all species
        self.eff_cs = np.concatenate([np.zeros((C, 1), np.int64), effort.cumsum(1)], axis=1)
        self.effort = effort
        self.n_species = occ.sum(0)                           # [C, Y]
        # since[s, c, i] = years between i and the last recorded year before i (capped).
        since = np.full((S, C, Y + 1), cap, dtype=np.int16)
        last = np.full((S, C), -10_000, dtype=np.int32)
        for i in range(Y + 1):
            since[:, :, i] = np.minimum(i - last, cap)
            if i < Y:
                last = np.where(occ[:, :, i], i, last)
        self.since = since
        A = ds.neighbours
        self.nbr = A
        self.deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1).astype(np.float32)
        codes, self.region_names = pd.factorize(ds.cells["region"])
        self.region_code = codes
        self.region_size = np.bincount(codes).astype(np.float32)

    def window(self, cs: np.ndarray, i: int, w: int) -> np.ndarray:
        """Sum over the w years before year index i (fewer at the start of the record)."""
        return cs[..., i] - cs[..., max(i - w, 0)]

    def lag(self, arr: np.ndarray, i: int, k: int) -> np.ndarray:
        j = i - k
        if j < 0:
            return np.zeros(arr.shape[:-1], dtype=arr.dtype)
        return arr[..., j]

    def nbr_mean(self, x: np.ndarray) -> np.ndarray:
        return (self.nbr @ x.astype(np.float32)) / self.deg

    def region_mean(self, x: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.region_code, weights=x.astype(np.float64))
        return (sums / self.region_size)[self.region_code]


def _env(pc: Precomputed, t: int, cols: list[str], prefix: str) -> dict[str, np.ndarray]:
    env_year = t - 1
    if env_year not in pc.ds.env:
        raise KeyError(f"No env grid for {env_year} (needed for label year {t})")
    df = pc.ds.env[env_year]
    return {f"{prefix}__{c}": df[c].values for c in cols}


@feature_group("climate")
def climate(pc, s, t, params):
    return _env(pc, t, CLIMATE, "climate")


@feature_group("landuse")
def landuse(pc, s, t, params):
    return _env(pc, t, LANDUSE, "landuse")


@feature_group("terrain")
def terrain(pc, s, t, params):
    return _env(pc, t, TERRAIN, "terrain")


@feature_group("soil")
def soil(pc, s, t, params):
    return _env(pc, t, pc.ds.soil_cols, "soil")


@feature_group("loc")
def loc(pc, s, t, params):
    c = pc.ds.cells
    return {"loc__lon": c["lon"].values, "loc__lat": c["lat"].values}


@feature_group("hist")
def hist(pc, s, t, params):
    """The species' own record in this cell before year t."""
    i = pc.ds.year_index(t)
    out = {}
    for k in params["lags"]:
        out[f"hist__occ_lag{k}"] = pc.lag(pc.occ[s], i, k)
    for w in params["windows"]:
        out[f"hist__occ_frac_{w}y"] = pc.window(pc.occ_cs[s], i, w) / w
        out[f"hist__log_count_{w}y"] = np.log1p(pc.window(pc.cnt_cs[s], i, w))
    out["hist__ever"] = pc.occ_cs[s, :, i] > 0
    out["hist__years_since_last"] = pc.since[s, :, i]
    return out


@feature_group("nbr")
def nbr(pc, s, t, params):
    """Share of the 8 neighbouring cells with records of the species."""
    i = pc.ds.year_index(t)
    out = {"nbr__occ_lag1": pc.nbr_mean(pc.lag(pc.occ[s], i, 1))}
    for w in params["windows"]:
        out[f"nbr__occ_frac_{w}y"] = pc.nbr_mean(pc.window(pc.occ_cs[s], i, w) / w)
    return out


@feature_group("region")
def region(pc, s, t, params):
    """How widespread the species was in the cell's region and the UK last year(s)."""
    i = pc.ds.year_index(t)
    prev1 = pc.lag(pc.occ[s], i, 1)
    out = {
        "region__prev_lag1": pc.region_mean(prev1),
        "region__uk_prev_lag1": np.full(prev1.shape, prev1.mean(), dtype=np.float32),
    }
    for w in params["windows"]:
        out[f"region__prev_{w}y"] = pc.region_mean(pc.window(pc.occ_cs[s], i, w) / w)
    return out


@feature_group("effort")
def effort(pc, s, t, params):
    """Recording effort: records of all nine species in and around the cell."""
    i = pc.ds.year_index(t)
    out = {
        "effort__log_records_lag1": np.log1p(pc.lag(pc.effort, i, 1)),
        "effort__n_species_lag1": pc.lag(pc.n_species, i, 1),
    }
    for w in params["windows"]:
        recs = pc.window(pc.eff_cs, i, w)
        out[f"effort__log_records_{w}y"] = np.log1p(recs)
        out[f"effort__nbr_log_records_{w}y"] = np.log1p(pc.nbr_mean(recs))
    return out


@feature_group("species")
def species(pc, s, t, params):
    n = len(pc.ds.cells)
    return {f"species__{sp}": np.full(n, sp_i == s, dtype=np.float32) for sp_i, sp in enumerate(pc.ds.species)}


def build_panel(pc: Precomputed, species: list[str], years: list[int], groups: list[str], params: dict):
    """Return X (features), y (1/0, -1 where the label year is not observed yet) and meta."""
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}; available: {list(FEATURE_GROUPS)}")
    ds = pc.ds
    n = len(ds.cells)
    blocks, ys, metas = [], [], []
    for sp in species:
        s = ds.species.index(sp)
        for t in years:
            cols: dict[str, np.ndarray] = {}
            for g in groups:
                cols.update(FEATURE_GROUPS[g](pc, s, t, params))
            blocks.append(pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}))
            i = ds.year_index(t)
            ys.append(pc.occ[s, :, i].astype(np.int8) if i < ds.n_years else np.full(n, -1, np.int8))
            metas.append(pd.DataFrame({
                "species": sp,
                "resolution": ds.resolution,
                "cell_id": ds.cells["cell_id"].values,
                "region": ds.cells["region"].values,
                "lon": ds.cells["lon"].values,
                "lat": ds.cells["lat"].values,
                "year": t,
                "is_target": ds.target_mask[sp],
                "target_inside": ds.target_mask_inside[sp],
            }))
    X = pd.concat(blocks, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["species"] = meta["species"].astype("category")
    return X, np.concatenate(ys), meta


def select_columns(columns, include: list[str], exclude: list[str]) -> list[str]:
    cols = list(columns)
    if include:
        cols = [c for c in cols if any(fnmatch.fnmatch(c, p) for p in include)]
    if exclude:
        cols = [c for c in cols if not any(fnmatch.fnmatch(c, p) for p in exclude)]
    if not cols:
        raise ValueError("Feature selection left no columns")
    return cols
