"""End to end: data -> features -> rolling-origin backtest -> 2026 forecast -> outputs."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import REPO_ROOT
from .data import load_dataset
from .evaluate import score_predictions, summarise
from .features import Precomputed, build_panel, select_columns
from .models import make_model


# Columns of backtest_predictions.csv / forecast_<year>.csv, before y and p. cell_id is the
# 5 km grid_id or the 10 km cell_10km, as `resolution` says; region is the cell's (majority)
# region; target_inside marks cells that are also targets under the "inside" border rule.
PRED_COLUMNS = ["species", "resolution", "cell_id", "region", "lon", "lat", "year", "target_inside"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare(cfg: dict):
    """Load data and build the feature panel for every year the run needs."""
    ds = load_dataset(cfg["data_dir"], last_label_year=cfg["forecast_year"] - 1)
    pc = Precomputed(ds, cap=cfg["features"]["params"]["years_since_cap"])
    first = min([cfg["train_start"], *cfg["backtest_years"]])
    years = list(range(first, cfg["forecast_year"] + 1))
    f = cfg["features"]
    X, y, meta = build_panel(pc, cfg["species"], years, f["groups"], f["params"])
    cols = select_columns(X.columns, f.get("include") or [], f.get("exclude") or [])
    return X[cols], y, meta


def _train_mask(cfg, meta, y, last_year):
    m = (meta["year"] >= cfg["train_start"]) & (meta["year"] <= last_year) & (y >= 0)
    regions = cfg["train_regions"]
    if regions == "target":
        m &= meta["is_target"]
    elif regions == "exclude_target":
        m &= ~meta["is_target"]
    elif regions != "all":
        raise ValueError(f"train_regions must be all | target | exclude_target, not {regions!r}")
    return m.to_numpy()


def fit_predict(cfg, X, y, meta, last_train_year: int, predict_year: int, importances: list | None = None) -> pd.DataFrame:
    """Train on label years <= last_train_year, predict every target cell in predict_year.

    If `importances` is a list, (group, Series) pairs of feature importances are appended to it.
    """
    train = _train_mask(cfg, meta, y, last_train_year)
    test = ((meta["year"] == predict_year) & meta["is_target"]).to_numpy()

    rate = cfg["negative_sample_rate"]
    weight = None
    if rate < 1:
        rng = np.random.default_rng(cfg["seed"] + predict_year)
        keep = (y == 1) | (rng.random(len(y)) < rate)
        train &= keep
        weight = np.where(y == 1, 1.0, 1.0 / rate)

    groups = [None] if cfg["model"]["pooled"] else cfg["species"]
    out = []
    for sp in groups:
        tr, te = train.copy(), test.copy()
        if sp is not None:
            is_sp = (meta["species"] == sp).to_numpy()
            tr &= is_sp
            te &= is_sp
        model = make_model(cfg["model"], cfg["seed"])
        model.fit(X[tr], y[tr], meta[tr], None if weight is None else weight[tr])
        imp = getattr(model, "feature_importances", lambda: None)()
        if importances is not None and imp is not None:
            importances.append((sp or "pooled", pd.Series(imp, index=X.columns)))
        p = np.clip(model.predict(X[te], meta[te]), *cfg["clip"])
        out.append(meta.loc[te, PRED_COLUMNS].assign(y=y[te], p=p))
    return pd.concat(out, ignore_index=True)


def write_submission(forecast: pd.DataFrame, out_dir: Path, year: int) -> list[Path]:
    """One CSV per species in the template's format (submission/forecast_<species>_<year>_<Region>.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sp, g in forecast.groupby("species", observed=True):
        region = g["region"].iloc[0]
        df = pd.DataFrame({
            "grid_id": g["cell_id"].to_numpy(),
            "Region": region,
            "Longitude..WGS84.": g["lon"].to_numpy(),
            "Latitude..WGS84.": g["lat"].to_numpy(),
            f"occurrence_probability_{year}": g["p"].to_numpy(),
            "forecast_year": year,
        })
        path = out_dir / f"forecast_{str(sp).lower()}_{year}_{region.replace(' ', '_')}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    return paths


def run(cfg: dict, backtest: bool = True, publish: bool = False) -> Path:
    out = Path(cfg["output_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    log(f"Run '{cfg['run_name']}': model={cfg['model']['name']} pooled={cfg['model']['pooled']} "
        f"species={len(cfg['species'])}")
    X, y, meta = prepare(cfg)
    log(f"Panel: {len(X):,} rows x {X.shape[1]} features")
    (out / "features.txt").write_text("\n".join(X.columns) + "\n")

    if backtest:
        preds = []
        for T in cfg["backtest_years"]:
            t0 = time.time()
            preds.append(fit_predict(cfg, X, y, meta, last_train_year=T - 1, predict_year=T))
            log(f"Backtest {T}: done in {time.time() - t0:.0f}s")
        pred = pd.concat(preds, ignore_index=True)
        pred.to_csv(out / "backtest_predictions.csv", index=False)
        scores = score_predictions(pred)
        scores.to_csv(out / "backtest_scores.csv", index=False)
        summary = summarise(scores)
        summary.to_csv(out / "backtest_summary.csv")
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
            print("\nBacktest (mean over years; deviance summed over target cells):")
            print(summary.to_string())

    fy = cfg["forecast_year"]
    importances: list = []
    forecast = fit_predict(cfg, X, y, meta, last_train_year=fy - 1, predict_year=fy, importances=importances)
    forecast.drop(columns="y").to_csv(out / f"forecast_{fy}.csv", index=False)
    if importances:
        imp = pd.DataFrame({name: s for name, s in importances})
        imp["mean"] = imp.mean(axis=1)
        imp.sort_values("mean", ascending=False).to_csv(out / "feature_importances.csv")
    paths = write_submission(forecast, out / "submission", fy)
    log(f"Forecast {fy}: wrote {len(paths)} files to {out / 'submission'}")

    if publish:
        dest = REPO_ROOT / "submission"
        for p in paths:
            shutil.copy(p, dest / p.name)
        log(f"Copied submission files to {dest}")
    return out
