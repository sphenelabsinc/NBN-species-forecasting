"""Extra dashboard data for the EDA views: Species profile, Pipeline and Literature.

Everything here is display data. It reads the Dataset built by `data.load_dataset()` and the
processed species files, and does not change how the pipeline models or scores.

- cell_years: which cells were recorded in which years, for the year-range maps.
- env_nodes: environment layers every 5 years, quantised to one byte per cell.
- monthly_counts: records per year and month, for the seasonality chart.
- load_literature: forecast/literature.yaml, the literature notes shown next to figures.
- run_settings: the config values the Pipeline tab shows for each run.

No 2026 data is used: years stop at the last label year (2025).
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LITERATURE = Path(__file__).with_name("literature.yaml")
ENV_NODE_STEP = 5      # environment layers kept every 5 years, plus the last year
NA_BYTE = 255          # quantised value used for a missing environment value


def cell_years(ds) -> dict:
    """Per species: parallel lists of cell index and year offset (from ds.year0) with a record."""
    out = {}
    for s, sp in enumerate(ds.species):
        cells, years = np.nonzero(ds.counts[s] > 0)
        out[sp] = {"c": cells.astype(int).tolist(), "y": years.astype(int).tolist()}
    return out


def env_nodes(ds, variables: list[str], dynamic: list[str]) -> dict:
    """Environment layers for the map: dynamic variables every few years, static ones once.

    Values are quantised to 0..254 between each variable's min and max over all kept years
    (255 = missing), then base64-encoded. The colour scale uses the 1st and 99th percentiles,
    so one year's map can be compared with another's.
    """
    years = sorted(ds.env)
    nodes = sorted(set(y for y in years if (y - years[0]) % ENV_NODE_STEP == 0) | {years[-1]})
    out = {"years": nodes, "vars": {}}
    for v in variables:
        static = v not in dynamic
        keep = [years[-1]] if static else nodes
        stack = np.stack([ds.env[y][v].to_numpy(dtype=float) for y in keep])
        finite = stack[np.isfinite(stack)]
        lo, hi = float(finite.min()), float(finite.max())
        c0, c1 = (float(x) for x in np.percentile(finite, [1, 99]))
        span = hi - lo or 1.0
        q = {}
        for y, row in zip(keep, stack):
            b = np.full(row.shape, NA_BYTE, dtype=np.uint8)
            ok = np.isfinite(row)
            b[ok] = np.clip(np.round((row[ok] - lo) / span * 254), 0, 254).astype(np.uint8)
            q["static" if static else str(y)] = base64.b64encode(b.tobytes()).decode("ascii")
        out["vars"][v] = {"static": static, "lo": lo, "hi": hi, "c0": c0, "c1": c1, "q": q}
    return out


def monthly_counts(data_dir: str | Path, species: list[str], year0: int, year1: int) -> dict:
    """Per species: records per (year, month) from the processed files, years year0..year1.

    Returns {"y0": year0, "n": [[12 counts] per year], "no_month": count}. Records without a month
    are counted separately, so the chart can say how many it leaves out.
    """
    out = {}
    for sp in species:
        path = Path(data_dir) / "NBN-atlas" / "species" / sp / f"{sp.lower()}_processed.csv"
        df = pd.read_csv(path, usecols=["Year", "Month"])
        df = df[df["Year"].between(year0, year1)]
        has = df["Month"].between(1, 12)
        grid = np.zeros((year1 - year0 + 1, 12), dtype=int)
        np.add.at(grid, (df.loc[has, "Year"].astype(int).to_numpy() - year0,
                         df.loc[has, "Month"].astype(int).to_numpy() - 1), 1)
        out[sp] = {"y0": year0, "n": grid.tolist(), "no_month": int((~has).sum())}
    return out


def load_literature(path: Path = LITERATURE) -> list[dict]:
    """Literature notes. Each entry needs an id, a citation and at least one point."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    seen = set()
    for e in entries:
        for key in ("id", "short", "title", "points"):
            if not e.get(key):
                raise ValueError(f"literature.yaml: entry {e.get('id', '?')!r} has no {key!r}")
        if e["id"] in seen:
            raise ValueError(f"literature.yaml: duplicate id {e['id']!r}")
        seen.add(e["id"])
        for p in e["points"]:
            if not p.get("figures"):
                raise ValueError(f"literature.yaml: a point in {e['id']!r} has no figures")
    return entries


def run_settings(cfg: dict) -> dict:
    """The run config values the Pipeline tab shows."""
    f, m = cfg.get("features", {}), cfg.get("model", {})
    return {
        "model": m.get("name"),
        "pooled": bool(m.get("pooled", True)),
        "calibration": m.get("calibration", "none"),
        "params": m.get("params") or {},
        "groups": f.get("groups", []),
        "include": f.get("include") or [],
        "exclude": f.get("exclude") or [],
        "train_start": cfg.get("train_start"),
        "backtest_years": cfg.get("backtest_years", []),
        "forecast_year": cfg.get("forecast_year"),
        "train_regions": cfg.get("train_regions", "all"),
        "negative_sample_rate": cfg.get("negative_sample_rate", 1.0),
    }
